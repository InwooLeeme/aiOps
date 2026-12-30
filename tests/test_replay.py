"""1년 운영 재생: 미래 값 차단, 장애 주입, 채점."""

import json
import sys
import unittest
import unittest.mock
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project"))
from daily_helpers import daily_rows
from data.daily_features import decode_csv
from replay import incidents as cases
from replay import run
from replay.scoring import summarize


class FakeService:
    """서버 대신 요청 순서와 시각을 기록한다."""

    def __init__(self, feedback=None):
        self.feedback = feedback or {"status": "waiting"}
        self.now = self.mode = self.shift = None
        self.calls = []
        self.uploads = []
        self.stored = 0
        self.issued = None
        self.starts = 0

    def set(self, now, forecast="ok", shift_days=0):
        self.now, self.mode, self.shift = now, forecast, shift_days

    def upload(self, raw):
        response = unittest.mock.Mock(status_code=200)
        try:
            rows = decode_csv(raw)
            if datetime.fromisoformat(rows[-1]["timestamp"]) > self.now:
                raise ValueError("future")
        except ValueError:
            response.status_code = 422
            return response
        self.stored += 1
        self.uploads.append(rows)
        response.json.return_value = {"feedback": self.feedback}
        return response

    def poll(self):
        self.calls.append((self.now, self.mode, self.shift))
        if self.now.hour or self.mode == "down":
            return None
        return {
            "predicted": 1.0,
            "kind": "main",
            "model_version": "1",
            "monitoring_eligible": 1,
        }

    def data_file(self):
        return str(self.stored)

    def last_evaluation(self):
        return {"status": "running"}

    def kill(self):
        self.calls.append("kill")

    def start(self):
        self.starts += 1


def world(incidents=(), count=60, start="2025-01-01T00:00:00"):
    observed = [{**r, "generation_mwh": 100.0} for r in daily_rows(count, start)]
    return run.World(daily_rows(20, "2024-12-12T00:00:00"), observed, incidents)


class ReplayDayTests(unittest.TestCase):
    def play(self, day, incidents=cases.INCIDENTS, service=None, state=None, **kwargs):
        service = service or FakeService()
        result = run.play_day(
            service, world(incidents, **kwargs), day, {} if state is None else state
        )
        return service, result

    def test_only_yesterday_and_earlier_is_uploaded(self):
        service, result = self.play(date(2025, 1, 20), ())
        self.assertEqual(service.uploads[0][-1]["timestamp"], "2025-01-19T00:00:00")
        self.assertEqual(result["issued_at"], "00:05")
        self.assertEqual(service.calls[-1][0], datetime(2025, 1, 20, 1))

    def test_server_copy_has_no_2025_answers_or_forecasts(self):
        with TemporaryDirectory() as folder:
            service = run.Service(Path(folder))
            service.prepare(b"seed")
            names = [p.name for p in service.root.rglob("*") if p.is_file()]
            self.assertFalse([n for n in names if "2025" in n and n.endswith(".csv")])
            self.assertIn("scheduler.py", names)
            self.assertNotIn("mlflow.db", names)

    def test_late_upload_skips_days_and_then_sends_everything(self):
        service, result = self.play(date(2025, 2, 12))
        self.assertEqual((service.uploads, result["upload"]), ([], "skipped"))
        service, _ = self.play(date(2025, 2, 15))
        self.assertEqual(service.uploads[0][-1]["timestamp"], "2025-02-14T00:00:00")

    def test_forecast_outages(self):
        _, blip = self.play(date(2025, 3, 5), count=70)
        self.assertEqual(blip["issued_at"], "00:30")
        service, outage = self.play(date(2025, 3, 20), count=90)
        self.assertIsNone(outage["predicted"])
        self.assertEqual(len(service.calls), 12)  # 00:05~00:55와 01:00

    def test_bad_files_are_rejected_and_the_normal_file_follows(self):
        service, result = self.play(date(2025, 4, 11), count=110)
        self.assertEqual([r["status"] for r in result["bad_uploads"]], [422] * 3)
        self.assertTrue(all(r["data_kept"] for r in result["bad_uploads"]))
        self.assertEqual(len(service.uploads), 1)

    def test_server_is_killed_once_during_training(self):
        state = {}
        service = FakeService({"status": "training", "cutoff_timestamp": "x"})
        _, result = self.play(date(2025, 5, 10), service=service, state=state)
        self.assertTrue(result["crash"]["during_training"])
        self.assertEqual((service.calls[0], service.starts), ("kill", 1))
        self.assertEqual(result["predicted"], 1.0)
        self.assertTrue(state["crashed"])

    def test_wrong_forecast_only_inside_the_incident(self):
        for day, shift in ((date(2025, 8, 9), 0), (date(2025, 8, 10), 9)):
            service, _ = self.play(day, count=240)
            self.assertEqual(service.calls[0][2], shift)

    def test_observed_values_change_only_during_incidents(self):
        row = {"capacity_mw": 100.0, "generation_mwh": 500.0}
        value = lambda day: cases.observed_row(row, day, cases.INCIDENTS)  # noqa: E731
        self.assertEqual(value(date(2025, 4, 30)), row)
        self.assertAlmostEqual(value(date(2025, 5, 1))["generation_mwh"], 192)
        gaps = [d for d in range(1, 32) if value(date(2025, 10, d)) is None]
        self.assertEqual(gaps, [5, 12, 19])


class ReplayScoringTests(unittest.TestCase):
    def day(self, day, predicted=10.0, status=None, cause=None, **kwargs):
        evaluation = status and {
            "cutoff": f"{day}T00:00:00",
            "status": status,
            "cause": cause,
            "retraining": None,
            "promoted_version": None,
        }
        return {
            "date": day,
            "predicted": predicted,
            "actual": 20.0,
            "previous_actual": 25.0,
            "kind": "main" if predicted else None,
            "bad_uploads": [],
            "evaluation": evaluation,
            **kwargs,
        }

    def test_detection_cause_and_false_alarms(self):
        bad = "performance_degraded"
        days = [
            self.day("2025-04-20", status=bad, cause="model_drift"),
            self.day("2025-05-01", status="ok"),
            self.day("2025-05-06", status=bad, cause="generation_shortfall"),
            self.day("2025-05-07", status=bad, cause="forecast_error"),
            # 끝난 뒤 14일은 정상으로도 장애로도 세지 않는다.
            self.day("2025-06-29", status=bad, cause="model_drift"),
            self.day("2025-06-30", status=bad, cause="model_drift"),
            self.day("2025-07-01", predicted=None),
        ]
        events = [
            {"now": "2025-07-01T01:00:00", "message": m}
            for m in ("[알림] 2025-07-01 예측을 발행하지 못했습니다: x", "일반 기록")
        ]
        result = summarize(days, events, cases.INCIDENTS)
        score = result["incidents"]["curtailment"]
        self.assertEqual(score["detected_after_days"], 6)
        self.assertEqual((score["alarms"], score["correct_cause"]), (2, 1))
        self.assertEqual((result["false_alarms"], result["clean_evaluations"]), (2, 2))
        self.assertEqual(result["missed_days"], ["2025-07-01"])
        self.assertEqual(result["alerts"], {"missed": 1})
        self.assertEqual(result["accuracy"], {"n": 6, "rmse": 10, "wape_pct": 50})
        self.assertEqual(result["persistence"]["rmse"], 5)
        json.dumps(result)


if __name__ == "__main__":
    unittest.main()
