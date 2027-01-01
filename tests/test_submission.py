"""전날 제출 시각과 시간별 예보 수집."""

import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project"))
from data import submission, weather
from scripts import fetch_hourly_forecasts as script


class SubmissionTests(unittest.TestCase):
    def test_forecast_is_always_published_before_submission(self):
        for submitted in submission.SUBMISSION_HOURS:
            for hour in range(24):
                target = datetime(2025, 6, 2, hour)
                offset = submission.usable_offset(target, submitted)
                published = target - timedelta(days=offset) + timedelta(hours=6)
                self.assertLessEqual(published, datetime(2025, 6, 1, submitted))

    def test_afternoon_hours_need_the_older_forecast(self):
        def offset(hour, submitted):
            return submission.usable_offset(datetime(2025, 6, 2, hour), submitted)

        self.assertEqual([offset(h, 17) for h in (9, 11, 12, 15)], [1, 1, 2, 2])
        self.assertEqual([offset(h, 10) for h in (4, 5, 12)], [1, 2, 2])


class HourlyCollectionTests(unittest.TestCase):
    def test_missing_values_stay_empty_and_collection_resumes(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))

        def request(url, start, end, points, hourly, **params):
            self.assertEqual(params, {"models": "icon_global"})
            stamps = [f"{start}T00:00", f"{end}T23:00"]
            values = {name: [1.0, 3.0] for name in hourly.split(",")}
            first = {**values, "cloud_cover_previous_day2": [None, 3.0]}
            other = {name: [3.0, 5.0] for name in values}
            return [{"hourly": {"time": stamps, **v}} for v in (first, other)]

        with patch.object(weather, "_request", side_effect=request) as called:
            script.collect("icon_global", root)
            count = called.call_count
            rows = script.collect("icon_global", root)
            self.assertEqual(called.call_count, count)
        row = rows["2024-01-01T00:00"]
        self.assertEqual(row["radiation_day1"], 2.0)
        self.assertIsNone(row["cloud_cover_day2"])


if __name__ == "__main__":
    unittest.main()
