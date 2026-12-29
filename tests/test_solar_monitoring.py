import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project"))
from serving_app.monitoring import drift_detector


class MonitoringTests(unittest.TestCase):
    def records(self, error=2.0):
        start = datetime(2024, 1, 1)
        return [
            {
                "timestamp": (start + timedelta(days=i)).isoformat(),
                "predicted": 10.0 + error,
                "actual": 10.0,
            }
            for i in range(168)
        ]

    def test_no_threshold_or_insufficient_observations_never_triggers_retraining(self):
        self.assertTrue(hasattr(drift_detector, "assess_drift"))
        self.assertEqual(
            drift_detector.assess_drift(self.records(), None)["status"],
            "threshold_unavailable",
        )
        self.assertFalse(drift_detector.assess_drift(self.records()[:10], 1.0)["ready"])

    def test_sustained_high_error_is_performance_degradation_not_proven_drift(self):
        self.assertTrue(hasattr(drift_detector, "assess_drift"))
        result = drift_detector.assess_drift(self.records(), 1.0)
        self.assertEqual(result["status"], "performance_degraded")
        self.assertAlmostEqual(result["rmse"], 2.0)
        self.assertEqual(
            drift_detector.assess_drift(self.records(), 3.0)["status"], "ok"
        )

    def test_duplicates_and_large_time_gaps_do_not_inflate_observation_count(self):
        self.assertTrue(hasattr(drift_detector, "assess_drift"))
        self.assertFalse(
            drift_detector.assess_drift(self.records()[:1] * 168, 1.0)["ready"]
        )
        records = self.records()
        records[-1]["timestamp"] = "2025-01-01T00:00:00"
        self.assertFalse(drift_detector.assess_drift(records, 1.0)["ready"])

    def test_wape_rule_catches_curtailment_that_rmse_rule_misses(self):
        # 발전량이 적은 날의 큰 비율 오차: RMSE는 기준 이하지만 WAPE는 크다.
        records = self.records(error=8.0)
        self.assertEqual(drift_detector.assess_drift(records, 10.0)["status"], "ok")
        result = drift_detector.assess_drift(records, 50.0, "wape")
        self.assertEqual(result["status"], "performance_degraded")
        self.assertEqual(result["metric"], "wape")
        self.assertEqual(
            drift_detector.assess_drift(records, 80.0, "wape")["status"], "ok"
        )

    def test_wape_rule_handles_window_without_any_generation(self):
        records = [{**r, "actual": 0.0} for r in self.records()]
        self.assertEqual(
            drift_detector.assess_drift(records, 50.0, "wape")["status"],
            "performance_degraded",
        )
        exact = [{**r, "predicted": 0.0} for r in records]
        self.assertEqual(
            drift_detector.assess_drift(exact, 50.0, "wape")["status"], "ok"
        )

    def test_rule_prefers_wape_and_keeps_rmse_for_older_models(self):
        rule = drift_detector.drift_rule
        self.assertEqual(
            rule({"drift_threshold_wape_pct": 56.0, "drift_threshold_mwh": 700.0}),
            {"threshold": 56.0, "metric": "wape"},
        )
        self.assertEqual(
            rule({"drift_threshold_mwh": 700.0}),
            {"threshold": 700.0, "metric": "rmse"},
        )
        self.assertIsNone(rule(None)["threshold"])

    def test_calibration_allows_short_gaps_but_not_long_ones(self):
        records = self.records()[:16]
        for i, record in enumerate(records):
            record["predicted"] = 10.0 + i
        # 세 구간의 WAPE는 65%, 75%, 85%이고 90번째 백분위수는 83%다.
        self.assertAlmostEqual(drift_detector.calibrate_wape_threshold(records), 83.0)
        del records[7]
        self.assertEqual(len(drift_detector.rolling_wape(records)), 2)
        long_gap = self.records()[:7] + self.records()[20:27]
        self.assertIsNone(drift_detector.calibrate_wape_threshold(long_gap))

    def test_fallback_share_blends_the_threshold(self):
        metadata = {
            "drift_threshold_wape_pct": 20.0,
            "fallback": {"drift_threshold_wape_pct": 40.0},
        }
        records = [{**r, "kind": "main"} for r in self.records()[:14]]
        rule = drift_detector.drift_rule
        self.assertEqual(rule(metadata, records)["threshold"], 20.0)
        for record in records[:7]:
            record["kind"] = "fallback"
        self.assertEqual(rule(metadata, records)["threshold"], 30.0)
        self.assertEqual(rule(metadata)["threshold"], 20.0)
