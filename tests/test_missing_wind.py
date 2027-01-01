"""풍속이 없는 공개 자료로 예측, 진단, 재학습하는 과정."""

import os
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project"))
from daily_helpers import daily_rows
from data import weather
from data.daily_features import (
    CORE_COLUMNS,
    NUMERIC_COLUMNS,
    SolarScaler,
    complete_point,
    load_rows,
    sample_windows,
)
from fastapi.testclient import TestClient
from serving_app import (
    alerts,
    diagnosis,
    fallback,
    forecasts,
    model_loader,
    reference,
    scheduler,
)
from serving_app.main import app
from serving_app.monitoring.retrain_trigger import retrain_at
from test_prediction_api import MeanGenerationModel, csv_bytes
from test_regional_model import fitted, generated, loaded
from test_weather_forecast import POINT

DATA = Path(__file__).resolve().parents[1] / "project/data"
NO_WIND_WEIGHTS = 15


def without_wind(rows):
    return [{**r, "wind_speed": None} for r in rows]


class WindFreeReferenceTests(unittest.TestCase):
    def test_new_reference_ignores_wind(self):
        rows = daily_rows(40, "2023-01-01T00:00:00")
        weights = reference.fit_weights(rows)
        self.assertEqual(len(weights), NO_WIND_WEIGHTS)
        self.assertEqual(weights, reference.fit_weights(without_wind(rows)))
        self.assertEqual(reference.required_columns(weights), CORE_COLUMNS)
        level = reference.GenerationLevel(rows, weights).factor("2023-02-10")
        self.assertNotEqual(level, 1.0)
        self.assertEqual(
            reference.GenerationLevel(without_wind(rows), weights).factor("2023-02-10"),
            level,
        )

    def test_saved_reference_with_wind_keeps_using_it(self):
        rows = daily_rows(20, "2023-01-01T00:00:00")
        weights = [0.0] * 15 + [1.0]
        expected = reference.expected_generation(weights, rows)
        self.assertAlmostEqual(expected[0], 200 / 1000 * 2.5 / 10)
        self.assertEqual(reference.required_columns(weights), NUMERIC_COLUMNS)
        levels = reference.GenerationLevel(without_wind(rows), weights)
        self.assertEqual(levels.factor("2023-01-21"), 1.0)

    def test_windows_follow_the_required_columns(self):
        rows = without_wind(daily_rows(16))
        self.assertEqual(list(sample_windows(rows)), [])
        self.assertEqual(len(list(sample_windows(rows, columns=CORE_COLUMNS))), 2)
        rows[3]["humidity"] = None
        self.assertEqual(list(sample_windows(rows, columns=CORE_COLUMNS)), [])

    def test_diagnosis_works_without_wind(self):
        rows = load_rows(DATA / "aggregated/jeju_solar_daily_2019_2024.csv")
        weights = reference.fit_weights([r for r in rows if r["timestamp"] < "2023"])
        samples = fallback.samples(rows, weights)
        model = fallback.fit(
            [s for s in samples if s.timestamp < "2023"],
            [s for s in samples if "2023-01" <= s.timestamp < "2023-07"],
            weights,
        )
        saved = {"diagnosis": diagnosis.fit(rows, model, "2023-01-01", "2024-01-01")}
        recent = [s for s in samples if "2023-08-01" <= s.timestamp < "2023-08-15"]
        records = model.records(recent)
        self.assertEqual(
            diagnosis.diagnose(records, without_wind(rows), saved),
            diagnosis.diagnose(records, rows, saved),
        )

    def test_retrained_model_is_checked_with_a_window_without_wind(self):
        weights = reference.fit_weights(daily_rows(60))
        history = fitted(generated(daily_rows(300, "2021-01-01T00:00:00")))
        history.reference = weights
        rows = without_wind(daily_rows(120, "2023-06-01T00:00:00"))
        with (
            patch.dict(os.environ, MODEL_SOURCE="mlflow"),
            patch(
                "serving_app.train_and_register.fine_tune",
                return_value={"gate_passed": True, "version": "2"},
            ),
            patch.object(model_loader, "promote_candidate") as promote,
        ):
            result = retrain_at(rows, rows[-1]["timestamp"], incumbent=loaded(history))
        self.assertEqual(result["status"], "promoted")
        self.assertEqual(len(promote.call_args.args[2]), 14)


class WindFreeServiceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.rows = without_wind(daily_rows(19, "2030-01-01T00:00:00"))
        history = fitted(generated(daily_rows(300, "2021-01-01T00:00:00")))
        history.reference = reference.fit_weights(daily_rows(60))
        self.model = loaded(history, validation_end="2029-12-31T00:00:00")
        for context in (
            patch.object(model_loader, "_model_cache", self.model),
            patch.dict(os.environ, MODEL_SOURCE="local", LOADING_MODE="lazy"),
            patch("data.storage.UPLOAD_DIR", str(self.root)),
            patch("serving_app.routers.data.UPLOAD_DIR", str(self.root)),
            patch.object(weather, "LIVE_REGION_CSV", self.root / "region.csv"),
            patch.object(alerts, "notify"),
            patch.object(
                app.state, "forecast_db_path", self.root / "f.db", create=True
            ),
            patch.object(
                forecasts, "now_kst", return_value=datetime(2030, 1, 20, 0, 5)
            ),
        ):
            self.enterContext(context)
        weather.save_live_region({"2030-01-20": POINT})
        self.client = self.enterContext(TestClient(app))

    def upload(self):
        raw = csv_bytes([{**r, "wind_speed": ""} for r in self.rows])
        response = self.client.post("/data/upload", files={"file": ("a.csv", raw)})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_upload_is_usable_and_forecast_is_issued_without_waiting(self):
        self.assertEqual(self.upload()["complete_days"], 19)
        result = scheduler.issue_forecast(self.root / "scheduled.db")
        self.assertEqual(result["status"], "issued")
        self.assertEqual(result["record"]["kind"], "main")

    def test_preview_example_can_be_sent_to_predict(self):
        self.upload()
        example = self.client.get("/data/preview").json()["example"]
        self.assertIsNone(example["sequence"][0]["wind_speed"])
        response = self.client.post("/predict", json=example)
        self.assertEqual(response.status_code, 200, response.text)

    def test_model_that_needs_wind_rejects_the_input(self):
        sequence = self.rows[:14]
        old = model_loader.LoadedModel(
            MeanGenerationModel(), SolarScaler().fit(daily_rows(20)), "old"
        )
        with patch.object(model_loader, "_model_cache", old):
            response = self.client.post("/predict", json={"sequence": sequence})
            self.assertEqual(response.status_code, 422)
            self.assertIn("풍속", response.json()["detail"])
            self.assertEqual(self.upload()["complete_days"], 0)

    def test_other_missing_values_are_still_rejected(self):
        sequence = [dict(r) for r in self.rows[:14]]
        sequence[5]["humidity"] = None
        response = self.client.post("/predict", json={"sequence": sequence})
        self.assertEqual(response.status_code, 422)
        self.assertFalse(complete_point(sequence[5], CORE_COLUMNS))


if __name__ == "__main__":
    unittest.main()
