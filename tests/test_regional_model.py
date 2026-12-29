"""지역 모델의 선택, 저장, 예측, 결측 허용 재학습과 자동 예측 검증."""

import copy
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project"))
from daily_helpers import daily_rows
from data import weather
from data.daily_features import SolarScaler, load_rows, sample_windows
from serving_app import (
    alerts,
    fallback,
    forecasts,
    model_loader,
    reference,
    regional,
    scheduler,
)
from serving_app import train_and_register as training
from test_prediction_api import csv_bytes
from test_weather_forecast import POINT

DATA = Path(__file__).resolve().parents[1] / "project/data"


def generated(rows, share=1.0):
    """예보 일사량에 비례해 발전하는 자료."""
    for row in rows:
        radiation = weather.lookup_region(row["timestamp"])["forecast_radiation"]
        row["generation_mwh"] = 200.0 * 24 * 0.008 * radiation * share
    return rows


def fitted(rows):
    data = fallback.samples(rows, [0.0] * 16)
    return fallback.fit(data[:-30], data[-30:], [0.0] * 16)


def loaded(model, version="1", **metadata):
    saved = {
        "model_type": "regional",
        "fallback": {**model.to_dict(), "drift_threshold_wape_pct": 25.0},
        "drift_threshold_wape_pct": 25.0,
        "validation_end": "2022-12-31T00:00:00",
        **metadata,
    }
    scaler = SolarScaler().fit(daily_rows(20))
    return model_loader.LoadedModel(None, scaler, version, version, saved)


class RegionalModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = fitted(generated(daily_rows(300, "2021-01-01T00:00:00")))

    def test_exported_keras_model_matches_the_saved_weights(self):
        exported = regional.to_keras(self.model)
        regional.check_export(exported, self.model)
        other = copy.deepcopy(self.model)
        other.weights[-1] += 0.1
        with self.assertRaisesRegex(ValueError, "가중치"):
            regional.check_export(exported, other)

    def test_prediction_uses_regional_forecast_capacity_and_level(self):
        rows = generated(daily_rows(15, "2023-05-01T00:00:00"))
        model = loaded(self.model)
        value = model.predict_one(rows[:14])
        self.assertAlmostEqual(value, rows[14]["generation_mwh"], delta=60)
        doubled = [{**r, "capacity_mw": 400.0} for r in rows[:14]]
        self.assertAlmostEqual(model.predict_one(doubled), value * 2, places=3)
        self.assertNotEqual(model.predict_one(rows[:14], POINT), value)
        with self.assertRaisesRegex(ValueError, "기상예보"):
            model.predict_one(daily_rows(14, "2035-01-01T00:00:00"))

    def test_window_and_full_history_give_the_same_prediction(self):
        rows = load_rows(DATA / "aggregated/jeju_solar_daily_2019_2024.csv")
        self.model.reference = reference.fit_weights(rows[:1000])
        model = loaded(self.model)
        window, target = next(
            (w, t) for w, t in sample_windows(rows) if t["timestamp"] > "2024-07"
        )
        day = target["timestamp"]
        direct = self.model.predict(
            day,
            fallback.latest_capacity(rows, day),
            weather.lookup_region(day),
            self.model.level(rows, day),
        )
        self.assertAlmostEqual(model.predict_one(window), direct)
        self.model.reference = [0.0] * 16

    def refit(self, rows, incumbent):
        with patch.object(
            training,
            "_log_and_register",
            side_effect=lambda model, scaler, metadata, passed, example, **k: (
                model,
                metadata,
                passed,
                example,
            ),
        ):
            return training.fine_tune(rows, incumbent=incumbent, promote=False)

    def test_refit_works_with_scattered_gaps_and_replaces_only_when_better(self):
        # 5일마다 하루씩 빠지면 연속 14일 입력은 하나도 만들 수 없다.
        rows = generated(daily_rows(150, "2023-06-01T00:00:00"), share=0.5)
        rows = [r for i, r in enumerate(rows) if i % 5]
        self.assertEqual(list(sample_windows(rows)), [])
        model, metadata, passed, example = self.refit(rows, loaded(self.model))
        self.assertTrue(passed)
        self.assertEqual(metadata["model_type"], "regional")
        self.assertEqual(metadata["parent_version"], "1")
        self.assertEqual(metadata["drift_threshold_wape_pct"], 25.0)
        self.assertEqual(metadata["metrics"]["validation"]["model"]["n_samples"], 14)
        self.assertLess(metadata["selection_end"], metadata["validation_start"])
        self.assertEqual(example.shape, (1, model.input_shape[-1]))
        replacement = fallback.FallbackModel.from_metadata(metadata)
        regional.check_export(model, replacement)
        # 이미 맞는 모델이면 바꾸지 않는다.
        _, _, passed, _ = self.refit(rows, loaded(replacement))
        self.assertFalse(passed)

    def test_refit_never_validates_on_data_the_model_has_seen(self):
        rows = generated(daily_rows(150, "2023-06-01T00:00:00"))
        incumbent = loaded(self.model, validation_end="2023-10-20T00:00:00")
        with self.assertRaisesRegex(ValueError, "종료 이후"):
            self.refit(rows, incumbent)


class RegionalSchedulerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.rows = daily_rows(40, "2030-01-01T00:00:00")
        history = generated(daily_rows(300, "2021-01-01T00:00:00"))
        self.model = loaded(fitted(history), validation_end="2029-12-31T00:00:00")
        for context in (
            patch.object(model_loader, "_model_cache", self.model),
            patch("data.storage.UPLOAD_DIR", str(self.root)),
            patch.object(weather, "LIVE_REGION_CSV", self.root / "region.csv"),
        ):
            self.enterContext(context)
        self.notify = self.enterContext(patch.object(alerts, "notify"))
        weather.save_live_region({"2030-01-20": POINT})

    def issue(self, skipped, minute):
        rows = [r for r in self.rows[:19] if r["timestamp"][:10] not in skipped]
        (self.root / "solar_a.csv").write_bytes(csv_bytes(rows))
        when = datetime(2030, 1, 20, 0, minute)
        with patch.object(forecasts, "now_kst", return_value=when):
            return scheduler.issue_forecast(self.root / "forecasts.db")

    def test_old_gap_does_not_delay_the_forecast(self):
        result = self.issue({"2030-01-10"}, minute=2)
        self.assertEqual(result["status"], "issued")
        self.assertEqual(result["record"]["kind"], "main")
        self.notify.assert_not_called()

    def test_missing_yesterday_waits_and_is_then_marked(self):
        self.assertEqual(self.issue({"2030-01-19"}, 2)["status"], "waiting_for_data")
        result = self.issue({"2030-01-19"}, 50)
        self.assertEqual(result["record"]["kind"], "fallback")
        self.notify.assert_called_once()


class RegionalTrainingTests(unittest.TestCase):
    def test_real_training_selects_saves_and_reloads_regional_model(self):
        rows = load_rows(DATA / "aggregated/jeju_solar_daily_2019_2024.csv")
        model, prepared, metadata, passed = training._train(rows, 1)
        scores = metadata["selection_candidates"]
        best = min(scores, key=lambda name: scores[name]["rmse"])
        self.assertEqual(metadata["selected_candidate"], best)
        self.assertEqual(best, "regional")
        self.assertTrue(passed)
        self.assertEqual(
            {s["n_samples"] for s in metadata["metrics"]["validation"].values()}, {112}
        )
        # 감지 기준은 학습용 예보가 아니라 2024년 하루 전 예보로 정한다.
        self.assertGreater(metadata["drift_threshold_wape_pct"], 25)
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "bundle"
            training.save_bundle(model, prepared["scaler"], metadata, directory)
            with patch.object(model_loader, "LOCAL_BUNDLE_DIR", directory):
                restored = model_loader._load_from_local()
        self.assertIsNotNone(restored.regional)
        window, target = list(sample_windows(rows))[-1]
        self.assertGreater(restored.predict_one(window), 0)


if __name__ == "__main__":
    unittest.main()
