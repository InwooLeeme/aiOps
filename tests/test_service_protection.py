"""입력 한계, API 키, 매일 자동 예측 검증."""

import asyncio
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project"))
from daily_helpers import daily_rows
from data import daily_features as daily
from data import storage
from fastapi.testclient import TestClient
from serving_app import forecasts, model_loader, scheduler
from serving_app.main import app
from test_prediction_api import csv_bytes
from test_solar_data import hourly_rows


class ServiceProtectionTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = self.root / "forecasts.db"
        self.rows = daily_rows(40, "2024-01-01T00:00:00")
        self.model = model_loader.LoadedModel(
            lambda x, training=False: [[0.5]],
            daily.SolarScaler().fit(self.rows),
            "test",
            metadata={"validation_end": "2023-12-31T00:00:00"},
        )
        for context in (
            patch.dict(
                os.environ,
                MODEL_SOURCE="local",
                LOADING_MODE="lazy",
                AUTO_FORECAST="0",
                API_KEY="",
            ),
            patch.object(model_loader, "_model_cache", self.model),
            patch.object(app.state, "forecast_db_path", self.db, create=True),
            patch.object(
                app.state, "request_log_path", self.root / "requests.log", create=True
            ),
            patch("serving_app.routers.data.UPLOAD_DIR", str(self.root)),
            patch("data.storage.UPLOAD_DIR", str(self.root)),
        ):
            stack.enter_context(context)
        self.client = stack.enter_context(TestClient(app))

    def upload(self, rows, **kwargs):
        return self.client.post(
            "/data/upload",
            files={"file": ("a.csv", csv_bytes(rows), "text/csv")},
            **kwargs,
        )

    def saved(self):
        return list(self.root.glob("solar_*.csv"))

    # 입력 한계
    def test_generation_is_limited_by_a_full_day_of_capacity(self):
        self.rows[3]["generation_mwh"] = 200.0 * 24
        daily.validate_rows(self.rows)
        self.rows[3]["generation_mwh"] += 1
        with self.assertRaisesRegex(ValueError, "2024-01-04 발전량"):
            daily.validate_rows(self.rows)

    def test_missing_or_absurd_capacity_cannot_bypass_the_limit(self):
        self.rows[3].update(generation_mwh=1e300, capacity_mw=None)
        with self.assertRaisesRegex(ValueError, "발전량"):
            daily.validate_rows(self.rows)
        self.rows[3].update(capacity_mw=1e300)
        with self.assertRaisesRegex(ValueError, "설비용량"):
            daily.validate_rows(self.rows)

    def test_hourly_files_are_limited_after_aggregation(self):
        raw = hourly_rows(24)
        raw[0]["generation_mwh"] = 9999
        with self.assertRaisesRegex(ValueError, "발전량"):
            daily.aggregate_hourly(raw)

    def test_rejected_uploads_do_not_replace_the_current_dataset(self):
        future = self.upload(daily_rows(15, "2099-01-01T00:00:00"))
        self.assertEqual(future.status_code, 422)
        self.assertIn("2099-01-15", future.json()["detail"])
        self.rows[0]["generation_mwh"] = 1e9
        self.assertEqual(self.upload(self.rows).status_code, 422)
        self.assertEqual(self.saved(), [])

    def test_impossible_prediction_input_is_rejected(self):
        self.rows[0]["generation_mwh"] = 9e9
        response = self.client.post("/predict", json={"sequence": self.rows[:14]})
        self.assertEqual(response.status_code, 422)

    def test_only_old_server_named_uploads_are_pruned(self):
        manual = self.root / "solar_jeju_2019_2024.csv"
        manual.write_text("keep")
        for i in range(4):
            path = self.root / f"solar_{i:032x}.csv"
            path.write_text("x")
            os.utime(path, (i, i))
        storage.prune_uploads(self.root, keep=2)
        self.assertEqual(
            sorted(p.name for p in self.saved()),
            [f"solar_{i:032x}.csv" for i in (2, 3)] + [manual.name],
        )

    def test_request_log_rotates_without_losing_recent_requests(self):
        body = {"sequence": []}
        with patch("serving_app.request_metrics.LOG_MAX_BYTES", 1):
            self.client.post("/predict", json=body)
            self.client.post("/predict", json=body)
        self.assertTrue((self.root / "requests.log.1").is_file())
        summary = self.client.get("/metrics/summary").json()
        self.assertEqual(summary["request_count"], 2)

    def test_ready_reports_whether_a_model_is_loaded(self):
        self.assertEqual(self.client.get("/ready").status_code, 200)
        with patch.object(model_loader, "_model_cache", None):
            self.assertEqual(self.client.get("/ready").status_code, 503)
            self.assertEqual(self.client.get("/health").status_code, 200)

    # API 키
    def test_key_protects_writes_and_logs_but_not_dashboard(self):
        with patch.dict(os.environ, API_KEY="비밀-key"):
            for headers in ({}, {"X-API-Key": "wrong"}):
                self.assertEqual(
                    self.upload(self.rows, headers=headers).status_code, 401
                )
                for path in ("/predict", "/simulation/run", "/unknown"):
                    self.assertEqual(
                        self.client.post(path, json={}, headers=headers).status_code,
                        401,
                    )
                for path in ("/logs", "/logs/solar_aiops.log"):
                    self.assertEqual(
                        self.client.get(path, headers=headers).status_code, 401
                    )
            for path in ("/", "/health", "/system/info", "/predictions/recent"):
                self.assertEqual(self.client.get(path).status_code, 200)
            info = self.client.get("/system/info").text
            self.assertIn('"api_key_required":true', info)
            self.assertNotIn("비밀", info)
        self.assertEqual(self.saved(), [])
        summary = self.client.get("/metrics/summary").json()
        self.assertEqual(summary["request_count"], 0)

    def test_correct_key_is_accepted_and_no_key_keeps_local_use_open(self):
        with patch.dict(os.environ, API_KEY="secret"):
            response = self.upload(self.rows, headers={"X-API-Key": "secret"})
            self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.upload(self.rows).status_code, 200)

    # 자동 예측
    def at(self, *when):
        return patch.object(forecasts, "now_kst", return_value=datetime(*when))

    def test_forecast_is_issued_once_and_counts_for_monitoring(self):
        with self.at(2024, 1, 20, 0, 5):
            (self.root / "solar_a.csv").write_bytes(csv_bytes(self.rows[:19]))
            first = scheduler.issue_forecast(self.db)
            again = scheduler.issue_forecast(self.db)
        self.assertEqual(first["status"], "issued")
        self.assertEqual(first["record"]["target_timestamp"], "2024-01-20T00:00:00")
        self.assertEqual(first["record"]["input_end_timestamp"], "2024-01-19T00:00:00")
        self.assertTrue(first["record"]["monitoring_eligible"])
        self.assertEqual(again["status"], "already_issued")

    def test_forecast_waits_for_yesterday_and_never_runs_late(self):
        path = self.root / "solar_a.csv"
        path.write_bytes(csv_bytes(self.rows[:18]))
        with self.at(2024, 1, 20, 0, 5):
            self.assertEqual(
                scheduler.issue_forecast(self.db)["status"], "waiting_for_data"
            )
        path.write_bytes(csv_bytes(self.rows[:19]))
        with self.at(2024, 1, 20, 1, 0):
            self.assertEqual(
                scheduler.issue_forecast(self.db)["status"], "outside_window"
            )
        with self.at(2024, 1, 20, 0, 10):
            self.assertEqual(scheduler.issue_forecast(self.db)["status"], "issued")

    def test_next_check_polls_after_midnight_and_otherwise_sleeps_until_it(self):
        wait = scheduler.seconds_until_next_check
        self.assertEqual(wait(datetime(2024, 1, 20, 0, 5)), scheduler.POLL_SECONDS)
        self.assertEqual(wait(datetime(2024, 1, 20, 23, 0)), 3601)

    def test_loop_survives_failures(self):
        calls = []

        async def stop_after_two(_):
            calls.append(1)
            if len(calls) == 2:
                raise asyncio.CancelledError

        with (
            patch.object(scheduler, "issue_forecast", side_effect=OSError("disk")),
            patch.object(scheduler.asyncio, "sleep", stop_after_two),
            self.assertLogs("solar_aiops", "ERROR") as logs,
            self.assertRaises(asyncio.CancelledError),
        ):
            asyncio.run(scheduler.run(self.db))
        self.assertEqual(len(logs.output), 2)


if __name__ == "__main__":
    unittest.main()
