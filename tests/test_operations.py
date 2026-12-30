"""결측일 예비 모델, 운영 알림, 감시 초기화 검증."""

import asyncio
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import ExitStack
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project"))
import requests
from daily_helpers import daily_rows
from data import weather
from data.daily_features import SolarScaler
from serving_app import (
    alerts,
    fallback,
    forecasts,
    model_loader,
    reference,
    scheduler,
)
from test_prediction_api import csv_bytes
from test_weather_forecast import POINT


def make_fallback():
    count = len(fallback.features("2030-01-01", POINT))
    # 이용률을 항상 0.025로 예측한다: 200MW × 24시간 × 0.025 = 120MWh.
    return {
        "version": 3,
        "center": [0.0] * count,
        "scale": [1.0] * count,
        "weights": [0.0] * count + [0.025],
        "reference": None,
        "drift_threshold_wape_pct": 30.0,
    }


class OperationsTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = self.root / "forecasts.db"
        self.rows = daily_rows(40, "2030-01-01T00:00:00")
        self.model = model_loader.LoadedModel(
            lambda x, training=False: [[0.5]],
            SolarScaler().fit(self.rows),
            "test",
            metadata={
                "validation_end": "2029-12-31T00:00:00",
                "fallback": make_fallback(),
            },
        )
        for context in (
            patch.object(model_loader, "_model_cache", self.model),
            patch("data.storage.UPLOAD_DIR", str(self.root)),
            patch.object(weather, "LIVE_CSV", self.root / "live.csv"),
            patch.object(weather, "LIVE_REGION_CSV", self.root / "region.csv"),
            patch.object(alerts, "_sent", {}),
            patch.dict(os.environ, ALERT_WEBHOOK_URL=""),
        ):
            stack.enter_context(context)
        self.notify = stack.enter_context(patch.object(alerts, "notify"))
        weather.save_live({"2030-01-20": POINT})
        weather.save_live_region({"2030-01-20": POINT})

    def at(self, *when):
        return patch.object(forecasts, "now_kst", return_value=datetime(*when))

    def store(self, rows):
        (self.root / "solar_a.csv").write_bytes(csv_bytes(rows))

    # 예비 모델
    def test_gap_waits_for_data_then_uses_fallback_and_marks_it(self):
        self.store([r for r in self.rows[:19] if r["timestamp"][:10] != "2030-01-10"])
        with self.at(2030, 1, 20, 0, 40):
            self.assertEqual(
                scheduler.issue_forecast(self.db)["status"], "waiting_for_data"
            )
        with self.at(2030, 1, 20, 0, 45):
            result = scheduler.issue_forecast(self.db)
        self.assertEqual(result["status"], "issued")
        self.assertEqual(result["record"]["kind"], "fallback")
        self.assertEqual(result["record"]["predicted"], 120.0)
        self.assertTrue(result["record"]["monitoring_eligible"])
        self.assertIn("예비 모델", self.notify.call_args.args[1])

    def test_complete_history_uses_main_model(self):
        self.store(self.rows[:19])
        with self.at(2030, 1, 20, 0, 50):
            result = scheduler.issue_forecast(self.db)
        self.assertEqual(result["record"]["kind"], "main")
        self.notify.assert_not_called()

    def test_old_model_or_stale_capacity_never_uses_fallback(self):
        self.store(self.rows[:10])
        with self.at(2030, 6, 20, 0, 50):
            self.assertEqual(
                scheduler.issue_forecast(self.db)["status"], "waiting_for_data"
            )
        del self.model.metadata["fallback"]
        with self.at(2030, 1, 20, 0, 50):
            self.assertEqual(
                scheduler.issue_forecast(self.db)["status"], "waiting_for_data"
            )

    def test_samples_never_read_target_day_observations(self):
        rows = daily_rows(20, "2024-01-01T00:00:00")
        weights = reference.fit_weights(rows)
        before = fallback.samples(rows, weights)[-1]
        rows[-1].update(capacity_mw=9999.0, cloud_cover=0.0, generation_mwh=7.0)
        after = fallback.samples(rows, weights)[-1]
        self.assertEqual((before.inputs, before.scale), (after.inputs, after.scale))
        self.assertEqual(after.actual, 7.0)

    def test_level_follows_recent_generation_and_needs_enough_days(self):
        rows = daily_rows(20, "2024-01-01T00:00:00")
        for row in rows:
            row["generation_mwh"] = 100.0
        weights = reference.fit_weights(rows)

        def factor(share, days=20, target="2024-01-21"):
            changed = [{**r, "generation_mwh": 100.0 * share} for r in rows[-days:]]
            return reference.GenerationLevel(changed, weights).factor(target)

        self.assertAlmostEqual(factor(1.0), 1.0, places=2)
        # 절반(제곱근)만 반영하고, 지나친 값은 범위로 제한한다.
        self.assertAlmostEqual(factor(0.64), 0.8, places=2)
        self.assertAlmostEqual(factor(0.01), 0.4**0.5, places=2)
        self.assertEqual(factor(0.64, days=4), 1.0)
        self.assertEqual(factor(0.64, target="2024-06-01"), 1.0)

    def test_scheduler_applies_the_recent_level(self):
        rows = [r for r in self.rows[:19] if r["timestamp"][:10] != "2030-01-10"]
        for row in rows:
            row["generation_mwh"] = 64.0
        self.store(rows)
        full = [{**r, "generation_mwh": 100.0} for r in rows]
        self.model.metadata["fallback"]["reference"] = reference.fit_weights(full)
        with self.at(2030, 1, 20, 0, 50):
            result = scheduler.issue_forecast(self.db)
        self.assertAlmostEqual(result["record"]["predicted"], 96.0, delta=1)

    def test_fit_recovers_relation_and_round_trips(self):
        rows = daily_rows(400, "2021-01-01T00:00:00")
        for row in rows:
            radiation = weather.lookup_region(row["timestamp"])["forecast_radiation"]
            row["generation_mwh"] = 200.0 * 24 * 0.01 * radiation
        # 보정값이 항상 1이 되도록 기준 가중치를 비운다.
        data = fallback.samples(rows, [0.0] * 16)
        model = fallback.fit(data[:300], data[300:350], [0.0] * 16)
        self.assertLess(model.rmse(data[350:]), 5)
        restored = fallback.FallbackModel.from_metadata({"fallback": model.to_dict()})
        self.assertEqual(restored.rmse(data), model.rmse(data))
        self.assertIsNone(fallback.FallbackModel.from_metadata({}))

    def test_each_version_reads_the_forecast_it_was_trained_on(self):
        rainy = {**POINT, "forecast_radiation": 1.0}
        weather.save_live_region({"2030-01-21": rainy})
        weather.save_live({"2030-01-21": POINT})
        saved = {**make_fallback(), "version": 2}
        old = fallback.FallbackModel.from_metadata({"fallback": saved})
        new = fallback.FallbackModel.from_metadata({"fallback": make_fallback()})
        self.assertEqual(old.forecast("2030-01-21"), POINT)
        self.assertEqual(new.forecast("2030-01-21"), rainy)
        self.assertEqual(old.to_dict()["version"], 2)

    def test_gap_day_fetches_only_the_regional_forecast(self):
        self.store([r for r in self.rows[:20] if r["timestamp"][:10] != "2030-01-10"])
        with (
            self.at(2030, 1, 21, 0, 50),
            patch.object(
                weather, "fetch_daily", return_value={"2030-01-21": POINT}
            ) as fetch,
        ):
            self.assertEqual(scheduler.issue_forecast(self.db)["status"], "issued")
        self.assertEqual(fetch.call_count, 1)
        self.assertEqual(fetch.call_args.kwargs["points"], weather.REGION_POINTS)

    def test_version_1_bundle_still_predicts_without_level(self):
        # 첫 입력(기온)의 최소-최대 정규화 값만 쓰는 예전 모델.
        saved = {
            "minimum": [0.0] * 15,
            "maximum": [20.0] + [1.0] * 14,
            "weights": [100.0] + [0.0] * 14 + [3.0],
        }
        model = fallback.FallbackModel.from_metadata({"fallback": saved})
        self.assertEqual(model.level(self.rows, "2030-01-20"), 1.0)
        self.assertAlmostEqual(model.predict("2030-01-20", 200.0, POINT), 53.0)

    # 기존 DB와 감시 초기화
    def test_existing_database_gains_kind_without_losing_rows(self):
        connection = sqlite3.connect(self.db)
        connection.execute("""CREATE TABLE forecasts (
            prediction_id TEXT PRIMARY KEY, model_version TEXT NOT NULL,
            target_timestamp TEXT NOT NULL, input_end_timestamp TEXT NOT NULL,
            issued_at TEXT NOT NULL, predicted REAL NOT NULL,
            monitoring_eligible INTEGER NOT NULL, exclusion_reason TEXT,
            forecast_context TEXT NOT NULL, actual REAL,
            UNIQUE(model_version, target_timestamp))""")
        connection.execute(
            "INSERT INTO forecasts VALUES ('a','test','2030-01-01T00:00:00',"
            "'2029-12-31T00:00:00','x',1,1,NULL,'current',NULL)"
        )
        connection.commit()
        connection.close()
        for _ in range(2):
            with forecasts.database(self.db) as db:
                rows = db.execute("SELECT kind FROM forecasts").fetchall()
            self.assertEqual([r["kind"] for r in rows], ["main"])

    def seed(self, start, days):
        for i in range(days):
            target = start + timedelta(days=i)
            context = forecasts.forecast_context(
                (target - timedelta(days=1)).isoformat(),
                now=target + timedelta(minutes=5),
            )
            forecasts.save_prediction(self.db, context, 1.0, self.model)

    def test_rollback_reset_ignores_forecasts_issued_before_it(self):
        self.seed(datetime(2030, 1, 1), 14)
        with forecasts.database(self.db) as db:
            db.execute("UPDATE forecasts SET actual=1")
            self.assertEqual(len(forecasts.monitoring_records(db, "test")), 14)
        with self.at(2030, 1, 14, 12):
            forecasts.reset_monitoring(self.db, "test")
        self.seed(datetime(2030, 1, 15), 1)
        with forecasts.database(self.db) as db:
            db.execute("UPDATE forecasts SET actual=1")
            records = forecasts.monitoring_records(db, "test")
        self.assertEqual([r["timestamp"][:10] for r in records], ["2030-01-15"])

    # 알림
    def test_overdue_actuals_are_reported(self):
        self.seed(datetime(2030, 1, 1), 2)
        with self.at(2030, 1, 4, 12):
            scheduler.check_overdue(self.db)
            self.notify.assert_not_called()
        with self.at(2030, 1, 6, 12):
            scheduler.check_overdue(self.db)
        self.assertIn("2건", self.notify.call_args.args[1])

    def test_missing_actuals_are_not_reported_every_day(self):
        self.seed(datetime(2030, 1, 1), 1)
        reported = []
        for day in range(2, 31):
            self.notify.reset_mock()
            with self.at(2030, 1, day, 1):
                scheduler.check_overdue(self.db)
            if self.notify.called:
                reported.append(day)
        # 3일이 지난 첫날과 7일 뒤에 한 번 더.
        self.assertEqual(reported, [5, 12])

    def test_missed_forecast_is_reported_after_the_hour(self):
        times = [datetime(2030, 1, 20, 0, 57), datetime(2030, 1, 20, 1, 2)]
        clock = SimpleNamespace(now=times[0])

        async def advance(_):
            if clock.now == times[1]:
                raise asyncio.CancelledError
            clock.now = times[1]

        with (
            patch.object(forecasts, "now_kst", side_effect=lambda: clock.now),
            patch.object(
                scheduler,
                "issue_forecast",
                side_effect=[
                    {"status": "waiting_for_weather"},
                    {"status": "outside_window"},
                ],
            ),
            patch.object(scheduler.asyncio, "sleep", advance),
            self.assertRaises(asyncio.CancelledError),
        ):
            asyncio.run(scheduler.run(self.db))
        self.assertIn("발행하지 못했습니다", self.notify.call_args.args[1])

    def test_evaluation_message_only_for_actionable_degradation(self):
        def message(status, training=None):
            return forecasts.evaluation_message(
                {
                    "model_version": "1",
                    "cutoff_timestamp": "2030-01-20T00:00:00",
                    "check": {
                        "status": status,
                        "wape_pct": 40.0,
                        "retraining": training,
                    },
                }
            )

        self.assertIsNone(message("ok"))
        self.assertIsNone(message("performance_degraded", {"status": "cooldown"}))
        promoted = {"status": "promoted", "served_model_version": "2"}
        self.assertIn("v2로 교체", message("performance_degraded", promoted))
        blocked = {"status": "blocked", "reason": "자료 부족"}
        self.assertIn("자료 부족", message("performance_degraded", blocked))


class AlertDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(alerts, "_sent", {}))

    def test_same_alert_is_sent_once_a_day(self):
        with (
            patch.dict(os.environ, ALERT_WEBHOOK_URL="https://hooks.example/x"),
            patch.object(alerts.threading, "Thread") as thread,
            self.assertLogs("solar_aiops", "WARNING"),
        ):
            alerts.notify("a", "첫 알림")
            alerts.notify("a", "첫 알림")
            alerts.notify("b", "다른 알림")
        self.assertEqual(thread.call_count, 2)

    def test_failure_never_raises_or_leaks_the_webhook_address(self):
        secret = "https://hooks.example/secret-token"
        with (
            patch.dict(os.environ, ALERT_WEBHOOK_URL=secret),
            patch.object(
                requests, "post", side_effect=requests.ConnectionError(secret)
            ),
            self.assertLogs("solar_aiops", "ERROR") as logs,
        ):
            self.assertFalse(alerts.send("문제"))
        self.assertNotIn("secret-token", "".join(logs.output))
        with (
            patch.dict(os.environ, ALERT_WEBHOOK_URL=secret),
            patch.object(requests, "post", return_value=Mock()) as post,
        ):
            self.assertTrue(alerts.send("문제"))
        self.assertIn("문제", post.call_args.kwargs["json"]["text"])


if __name__ == "__main__":
    unittest.main()
