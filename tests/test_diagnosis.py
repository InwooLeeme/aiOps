"""성능 저하 원인 분류와 원인별 대응 검증."""

import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project"))
from data import weather
from data.daily_features import load_rows
from serving_app import config, diagnosis, fallback, forecasts, model_loader
from serving_app.monitoring.retrain_trigger import check_and_trigger
from serving_app.reference import fit_weights

DATA = Path(__file__).resolve().parents[1] / "project/data"


class DiagnosisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_rows(DATA / "aggregated/jeju_solar_daily_2019_2024.csv")
        cls.weights = fit_weights([r for r in cls.rows if r["timestamp"] < "2023"])
        samples = fallback.samples(cls.rows, cls.weights, version=2)
        cls.forecast = fallback.fit(
            [s for s in samples if s.timestamp < "2023"],
            [s for s in samples if "2023-01" <= s.timestamp < "2023-07"],
            cls.weights,
            version=2,
        )
        reference = diagnosis.fit(cls.rows, cls.forecast, "2023-01-01", "2024-01-01")
        json.dumps(reference, allow_nan=False)
        cls.metadata = {"diagnosis": reference}

    def window(self, rows, start="2023-08-01", kind="main", days=14):
        """예비 모델의 예측을 예측값으로 쓰는 14건."""
        first = datetime.fromisoformat(start)
        wanted = {(first + timedelta(days=i)).isoformat() for i in range(days)}
        samples = fallback.samples(rows, self.weights, version=2)
        data = [s for s in samples if s.timestamp in wanted]
        self.assertEqual(len(data), days)
        return [{**r, "kind": kind} for r in self.forecast.records(data)]

    def changed(self, factor):
        return [
            {**r, "generation_mwh": r["generation_mwh"] * factor}
            if r["generation_mwh"] is not None and r["timestamp"] >= "2023-08"
            else r
            for r in self.rows
        ]

    def diagnose(self, records, rows=None):
        return diagnosis.diagnose(records, rows or self.rows, self.metadata)

    def test_low_and_high_generation_are_separated_from_forecast_error(self):
        for factor, cause in (
            (0.5, "generation_shortfall"),
            (1.6, "generation_surplus"),
        ):
            rows = self.changed(factor)
            result = self.diagnose(self.window(rows), rows)
            self.assertEqual(result["cause"], cause)
            self.assertEqual(result["action"], diagnosis.RETRAIN)

    def test_wrong_weather_forecast_holds_retraining(self):
        original = weather.lookup

        def wrong(stamp):
            point = original(stamp)
            if str(stamp)[:7] != "2023-08":
                return point
            return {**point, "forecast_radiation": 2.0, "forecast_cloud_cover": 10.0}

        with patch.object(weather, "lookup", side_effect=wrong):
            result = self.diagnose(self.window(self.rows))
        self.assertEqual(result["cause"], "forecast_error")
        self.assertEqual(result["action"], diagnosis.HOLD)

    def test_normal_inputs_point_to_the_model(self):
        self.assertEqual(self.diagnose(self.window(self.rows))["cause"], "model_drift")

    def test_missing_observations_and_fallback_days_request_data_check(self):
        result = self.diagnose(self.window(self.rows, kind="fallback"))
        self.assertEqual(result["cause"], "data_gap")
        self.assertEqual(result["action"], diagnosis.CHECK_DATA)
        rows = [
            {**r, "cloud_cover": None} if r["timestamp"] >= "2023-08" else r
            for r in self.rows
        ]
        self.assertEqual(
            self.diagnose(self.window(self.rows), rows)["cause"], "data_gap"
        )

    def test_real_2024_level_change_is_reported(self):
        # 발전량이 줄기 전 수준으로 예측하던 모델을 가정한다.
        records = [
            {**r, "predicted": r["actual"] * 1.4}
            for r in self.window(self.rows, "2024-09-01")
        ]
        result = self.diagnose(records)
        self.assertEqual(result["cause"], "generation_shortfall")
        self.assertLess(result["evidence"]["generation_level_pct"], -20)

    def test_older_models_have_no_diagnosis(self):
        self.assertIsNone(diagnosis.diagnose([{}], self.rows, {}))


class ActionTests(unittest.TestCase):
    records = [
        {
            "timestamp": f"2024-01-{day:02d}T00:00:00",
            "predicted": 20.0,
            "actual": 10.0,
        }
        for day in range(1, 15)
    ]
    incumbent = SimpleNamespace(metadata={})

    def trigger(self, cause, **kwargs):
        with (
            patch.dict(os.environ, MODEL_SOURCE="mlflow"),
            patch.object(diagnosis, "diagnose", **cause),
            patch(
                "serving_app.monitoring.retrain_trigger.retrain_at",
                return_value={"status": "gate_rejected"},
            ) as train,
        ):
            result = check_and_trigger(
                self.records, 5.0, rows=[], incumbent=self.incumbent, **kwargs
            )
        return result["retraining"]["status"], train.call_count

    def test_only_retrainable_causes_start_training(self):
        def cause(action):
            return {"return_value": {"cause": "x", "action": action, "message": "이유"}}

        self.assertEqual(self.trigger(cause("retrain")), ("gate_rejected", 1))
        self.assertEqual(self.trigger(cause("hold")), ("skipped", 0))
        self.assertEqual(self.trigger(cause("check_data")), ("skipped", 0))
        self.assertEqual(
            self.trigger(cause("hold"), force_retrain=True), ("gate_rejected", 1)
        )

    def test_diagnosis_failure_does_not_stop_retraining(self):
        with self.assertLogs("solar_aiops", "ERROR"):
            result = self.trigger({"side_effect": RuntimeError("broken")})
        self.assertEqual(result, ("gate_rejected", 1))

    def test_training_is_forced_after_consecutive_holds(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "forecasts.db"

            def save(day, status):
                result = json.dumps({"check": {"retraining": {"status": status}}})
                with forecasts.database(path) as db:
                    db.execute(
                        "INSERT INTO monitoring_runs VALUES ('1', ?, ?)",
                        (f"2024-01-{day:02d}T00:00:00", result),
                    )

            def held(day):
                with forecasts.database(path) as db:
                    return forecasts.held_long_enough(
                        db, "1", f"2024-01-{day:02d}T00:00:00"
                    )

            save(1, "gate_rejected")
            for day in range(2, 2 + config.MAX_CONSECUTIVE_HOLDS):
                self.assertFalse(held(day))
                save(day, "skipped")
            self.assertTrue(held(2 + config.MAX_CONSECUTIVE_HOLDS))

    def test_alert_includes_the_suspected_cause(self):
        message = forecasts.evaluation_message(
            {
                "model_version": "1",
                "cutoff_timestamp": "2024-01-14T00:00:00",
                "check": {
                    "status": "performance_degraded",
                    "wape_pct": 40.0,
                    "diagnosis": {"message": "예보가 어긋났습니다"},
                    "retraining": {"status": "skipped"},
                },
            }
        )
        self.assertIn("의심 원인: 예보가 어긋났습니다", message)
        self.assertIn("재학습하지 않고", message)


class RetrainedDiagnosisTests(unittest.TestCase):
    def test_reference_is_inherited_by_retrained_models(self):
        from data.daily_features import SolarScaler
        from serving_app import train_and_register as training
        from test_model_training import constant_model, rows

        source = rows("2024-01-01", 120)
        incumbent = model_loader.LoadedModel(
            constant_model(),
            SolarScaler().fit(source),
            "1",
            "1",
            {"validation_end": "2023-12-31T00:00:00", "diagnosis": {"weights": [1]}},
        )
        with (
            patch.object(training, "_fit"),
            patch.object(
                training,
                "_log_and_register",
                side_effect=lambda model, scaler, metadata, *a, **k: metadata,
            ),
        ):
            metadata = training.fine_tune(source, incumbent=incumbent)
        self.assertEqual(metadata["diagnosis"], {"weights": [1]})


if __name__ == "__main__":
    unittest.main()
