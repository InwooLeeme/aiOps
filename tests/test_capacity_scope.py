"""집계 설비용량 보정의 적용 범위와 기존 모델 호환 검증."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project"))
from daily_helpers import daily_rows
from data import capacity, weather
from data.capacity import NO_SCOPE, CapacityScope
from data.daily_features import ALL_FEATURES, FEATURE_COLUMNS, SolarScaler
from serving_app import fallback, reference
from test_weather_forecast import POINT, vectors

HALF = CapacityScope("2024-06-01", 0.5)
CAPACITY = FEATURE_COLUMNS.index("capacity_mw")


class CapacityScopeTests(unittest.TestCase):
    def scaler(self, scope):
        rows = daily_rows(10, "2022-01-01T00:00:00")
        rows[0]["capacity_mw"] = 100.0
        return SolarScaler().fit(rows, vectors(), scope)

    def test_only_dates_after_the_change_are_scaled(self):
        self.assertEqual(HALF.apply("2024-05-31T00:00:00", 400), 400)
        self.assertEqual(HALF.apply("2024-06-01T00:00:00", 400), 200)
        for factor in (0, -1, 1.1):
            with self.assertRaises(ValueError):
                CapacityScope("2024-06-01", factor)

    def test_setting_can_change_or_disable_the_factor(self):
        for value, factor in (("", capacity.FACTOR), ("1", 1.0), ("0.8", 0.8)):
            with patch.dict(os.environ, CAPACITY_SCOPE_FACTOR=value):
                self.assertEqual(capacity.configured().factor, factor)

    def test_window_scales_history_and_forecast_without_changing_rows(self):
        rows = daily_rows(14, "2024-05-19T00:00:00")
        plain = self.scaler(NO_SCOPE).transform_window(rows, POINT)
        scaled = self.scaler(HALF).transform_window(rows, POINT)
        # 5월 31일까지는 같고, 6월 1일 행과 6월 2일 예보만 달라진다.
        self.assertEqual([r[:8] for r in plain[:13]], [r[:8] for r in scaled[:13]])
        self.assertEqual(plain[13][CAPACITY], 1.0)
        self.assertEqual(scaled[13][CAPACITY], 0.0)
        self.assertEqual(scaled[0][-1], plain[0][-1] / 2)
        self.assertEqual({r["capacity_mw"] for r in rows}, {200.0})

    def test_scaler_keeps_its_scope_and_old_files_stay_unscaled(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "scaler.json"
            self.scaler(HALF).save(path)
            self.assertEqual(SolarScaler.load(path).scope, HALF)
            saved = json.loads(path.read_text())
            del saved["capacity_scope"]
            path.write_text(json.dumps(saved))
            old = SolarScaler.load(path)
        self.assertEqual(old.scope, NO_SCOPE)
        self.assertEqual(old.features, ALL_FEATURES)

    def test_fallback_and_level_use_the_same_scope(self):
        rows = daily_rows(40, "2024-06-01T00:00:00")
        for row in rows:
            row["generation_mwh"] = 100.0
        weights = reference.fit_weights(rows, HALF)
        self.assertAlmostEqual(
            reference.GenerationLevel(rows, weights, HALF).factor("2024-07-10"),
            1.0,
            places=2,
        )
        saved = {
            "version": 3,
            "center": [0.0] * 14,
            "scale": [1.0] * 14,
            "weights": [0.0] * 14 + [0.02],
            "reference": weights,
        }
        old = fallback.FallbackModel.from_metadata({"fallback": saved})
        new = fallback.FallbackModel.from_metadata(
            {"fallback": {**saved, "capacity_scope": HALF.to_dict()}}
        )
        point = weather.lookup_region("2024-07-10")
        self.assertAlmostEqual(old.predict("2024-07-10", 200.0, point), 96.0)
        self.assertAlmostEqual(new.predict("2024-07-10", 200.0, point), 48.0)
        self.assertEqual(new.to_dict()["capacity_scope"], HALF.to_dict())


if __name__ == "__main__":
    unittest.main()
