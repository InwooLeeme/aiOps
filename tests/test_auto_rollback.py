"""교체한 모델과 이전 모델의 비교, 자동 되돌리기."""

import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project"))
from daily_helpers import daily_rows
from data import weather
from serving_app import alerts, forecasts, model_loader, scheduler
from test_prediction_api import csv_bytes
from test_regional_model import fitted, generated, loaded
from test_weather_forecast import POINT

START = datetime(2030, 1, 1)


def model(version="2", **metadata):
    return SimpleNamespace(
        registry_version=version,
        version="production",
        metadata={
            "validation_end": "2029-12-31T00:00:00",
            "drift_threshold_wape_pct": 1000.0,
            "parent_version": "1",
            **metadata,
        },
    )


class AutoRollbackTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = self.root / "forecasts.db"
        self.model = model()
        for context in (
            patch.object(model_loader, "_model_cache", self.model),
            patch.object(model_loader, "_previous_cache", {}),
            patch.dict(os.environ, MODEL_SOURCE="mlflow"),
        ):
            self.enterContext(context)
        self.notify = self.enterContext(patch.object(alerts, "notify"))
        self.rollback = self.enterContext(patch.object(model_loader, "rollback"))

    def at(self, when):
        return patch.object(forecasts, "now_kst", return_value=when)

    def run_days(self, count, predicted, previous, first=0):
        """실제 발전량은 매일 100이다. 다음 날 관측까지 연결한 결과를 돌려준다."""
        rows = []
        for i in range(first, first + count):
            day = START + timedelta(days=i)
            with self.at(day + timedelta(minutes=5)):
                context = forecasts.forecast_context(
                    (day - timedelta(days=1)).isoformat()
                )
                forecasts.save_prediction(
                    self.db, context, predicted, self.model, previous=previous
                )
        for i in range(first + count):
            stamp = (START + timedelta(days=i)).isoformat()
            rows.append({"timestamp": stamp, "generation_mwh": 100.0})
        with self.at(START + timedelta(days=first + count, minutes=2)):
            return forecasts.reconcile(self.db, rows)

    def test_worse_model_is_rolled_back_only_after_the_full_window(self):
        result = self.run_days(13, 120.0, ("1", 110.0))
        self.assertEqual(result["status"], "waiting")
        self.rollback.assert_not_called()
        result = self.run_days(1, 120.0, ("1", 110.0), first=13)
        self.assertEqual(result["status"], "rolled_back")
        self.assertEqual(result["served_model_version"], "1")
        self.assertEqual(result["comparison"]["rmse"], 20.0)
        self.assertEqual(result["comparison"]["previous_rmse"], 10.0)
        self.assertEqual(self.rollback.call_args.args[0], "1")
        self.assertIn("자동으로 되돌렸습니다", self.notify.call_args.args[1])
        # 되돌린 모델은 예전 오차가 아니라 새 예측부터 다시 평가한다.
        with forecasts.database(self.db) as db:
            row = db.execute("SELECT model_version FROM monitoring_resets").fetchone()
        self.assertEqual(row[0], "1")

    def test_small_difference_keeps_the_new_model(self):
        result = self.run_days(14, 110.4, ("1", 110.0))
        self.assertEqual(result["status"], "evaluated")
        self.rollback.assert_not_called()

    def test_predictions_of_another_previous_model_are_not_compared(self):
        self.run_days(14, 120.0, ("9", 100.0))
        self.rollback.assert_not_called()

    def test_local_mode_never_rolls_back(self):
        with patch.dict(os.environ, MODEL_SOURCE="local"):
            self.run_days(14, 120.0, ("1", 100.0))
        self.rollback.assert_not_called()

    def test_failed_rollback_alerts_and_keeps_monitoring(self):
        self.rollback.side_effect = ValueError("저장소 오류")
        with self.assertLogs("solar_aiops", "ERROR"):
            result = self.run_days(14, 120.0, ("1", 100.0))
        self.assertEqual(result["status"], "evaluated")
        self.assertIn("되돌리지 못했습니다", self.notify.call_args.args[1])

    def test_first_saved_comparison_is_kept(self):
        with self.at(START + timedelta(minutes=5)):
            context = forecasts.forecast_context("2029-12-31T00:00:00")
            for value in (10.0, 99.0):
                forecasts.save_prediction(
                    self.db, context, value, self.model, previous=("1", value)
                )
        with forecasts.database(self.db) as db:
            saved = db.execute("SELECT predicted FROM previous_predictions").fetchall()
        self.assertEqual([r[0] for r in saved], [10.0])

    def test_summary_reports_the_comparison(self):
        self.run_days(3, 120.0, ("1", 110.0))
        compared = forecasts.summary(self.db, self.model)["comparison"]
        self.assertEqual((compared["count"], compared["required"]), (3, 14))
        self.assertFalse(compared["worse"])
        first = model("1", parent_version=None)
        self.assertIsNone(forecasts.summary(self.db, first)["comparison"])


class PreviousModelTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(model_loader, "_previous_cache", {}))

    def test_previous_model_is_loaded_once(self):
        previous = model("1", parent_version=None)
        with patch.object(
            model_loader, "_load_from_mlflow", return_value=previous
        ) as load:
            for _ in range(2):
                self.assertIs(model_loader.previous_model(model()), previous)
        load.assert_called_once_with(version="1")

    def test_first_local_and_demo_models_have_no_previous_model(self):
        with patch.object(model_loader, "_load_from_mlflow") as load:
            for candidate in (
                model("1", parent_version=None),
                model(None),
                model(simulation=True),
            ):
                self.assertIsNone(model_loader.previous_model(candidate))
        load.assert_not_called()

    def test_comparison_failure_never_stops_the_forecast(self):
        with (
            patch.object(model_loader, "_load_from_mlflow", side_effect=OSError),
            self.assertLogs("solar_aiops", "ERROR"),
        ):
            self.assertIsNone(forecasts.previous_prediction(model(), lambda m: 1.0))
        previous = model("1", parent_version=None)
        with (
            patch.object(model_loader, "previous_model", return_value=previous),
            self.assertLogs("solar_aiops", "ERROR"),
        ):
            self.assertIsNone(forecasts.previous_prediction(model(), lambda m: 1 / 0))

    def test_scheduler_saves_what_the_previous_model_would_predict(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        weights = fitted(generated(daily_rows(300, "2021-01-01T00:00:00")))
        old = loaded(weights, "1", validation_end="2029-12-31T00:00:00")
        halved = fitted(generated(daily_rows(300, "2021-01-01T00:00:00"), share=0.5))
        new = loaded(
            halved, "2", validation_end="2029-12-31T00:00:00", parent_version="1"
        )
        rows = daily_rows(19, "2030-01-01T00:00:00")
        (root / "solar_a.csv").write_bytes(csv_bytes(rows))
        for context in (
            patch.object(model_loader, "_model_cache", new),
            patch.object(model_loader, "_load_from_mlflow", return_value=old),
            patch("data.storage.UPLOAD_DIR", str(root)),
            patch.object(weather, "LIVE_REGION_CSV", root / "region.csv"),
            patch.object(
                forecasts, "now_kst", return_value=datetime(2030, 1, 20, 0, 5)
            ),
        ):
            self.enterContext(context)
        weather.save_live_region({"2030-01-20": POINT})
        record = scheduler.issue_forecast(root / "f.db")["record"]
        with forecasts.database(root / "f.db") as db:
            saved = db.execute("SELECT * FROM previous_predictions").fetchone()
        self.assertEqual(saved["prediction_id"], record["prediction_id"])
        self.assertEqual(saved["model_version"], "1")
        self.assertAlmostEqual(saved["predicted"], record["predicted"] * 2, delta=5)


if __name__ == "__main__":
    unittest.main()
