"""대상일 기상예보의 단위, 시간 경계, 기존 모델 호환 검증."""

import sys
import tempfile
import unittest
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project"))
import numpy as np
from daily_helpers import daily_rows
from data import weather
from data.daily_features import ALL_FEATURES, FEATURE_COLUMNS, SolarScaler
from fastapi.testclient import TestClient
from serving_app import forecasts, model_loader, scheduler
from serving_app.lstm_model import build_daily_residual, build_model
from serving_app.main import app
from serving_app.train_and_register import _partition, save_bundle
from test_prediction_api import csv_bytes

POINT = {
    "forecast_temperature": 10.0,
    "forecast_humidity": 50.0,
    "forecast_wind_speed": 3.0,
    "forecast_cloud_cover": 5.0,
    "forecast_radiation": 20.0,
}


def vectors():
    low = dict.fromkeys(POINT, 0.0)
    return [weather.feature_vector(p, 200.0) for p in (low, POINT)]


class WeatherForecastTests(unittest.TestCase):
    def setUp(self):
        self.stack = self.enterContext(ExitStack())
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.live = self.root / "live.csv"
        self.stack.enter_context(patch.object(weather, "LIVE_CSV", self.live))
        self.stack.enter_context(
            patch.object(weather, "LIVE_REGION_CSV", self.root / "live-region.csv")
        )
        self.rows = daily_rows(40, "2030-01-01T00:00:00")
        self.scaler = SolarScaler().fit(self.rows, vectors())
        # 마지막 날 일사량 채널만 읽어 예보가 실제로 전달되는지 확인한다.
        channel = ALL_FEATURES.index("forecast_radiation")
        self.model = model_loader.LoadedModel(
            lambda x, training=False: x[:, -1, channel],
            self.scaler,
            "test",
            metadata={"validation_end": "2029-12-31T00:00:00"},
        )

    def test_bundled_file_covers_all_observations_in_expected_units(self):
        points = weather.read_csv(weather.FORECAST_CSV)
        self.assertEqual(len(points), 2192)
        self.assertEqual(points["2019-01-01"]["forecast_cloud_cover"], 7.8)
        self.assertGreater(max(p["forecast_cloud_cover"] for p in points.values()), 9)

    def test_invalid_or_wrong_unit_values_are_rejected(self):
        for change in ({"forecast_cloud_cover": 78}, {"forecast_radiation": "nan"}):
            with self.assertRaises(ValueError):
                weather.validate_point({**POINT, **change})

    def test_window_uses_only_the_target_day_forecast_and_latest_capacity(self):
        self.rows[13]["capacity_mw"] = 100.0
        window = self.scaler.transform_window(self.rows[:14], POINT)
        self.assertEqual(np.shape(window), (14, len(ALL_FEATURES)))
        self.assertEqual(window[0][8:], window[-1][8:])
        # 일사량은 최댓값(1.0), 설비용량을 곱한 값은 용량이 절반이라 0.5다.
        self.assertEqual(window[0][ALL_FEATURES.index("forecast_radiation")], 1.0)
        self.assertEqual(window[0][-1], 0.5)

    def test_training_skips_days_without_forecast_instead_of_filling(self):
        weather.save_live({"2030-01-15": POINT})
        samples = [(self.rows[:14], self.rows[14]), (self.rows[1:15], self.rows[15])]
        partition = _partition(samples, self.scaler)
        self.assertEqual(partition["timestamps"], ["2030-01-15T00:00:00"])
        self.assertEqual(partition["X"].shape, (1, 14, len(ALL_FEATURES)))

    def test_prediction_finds_stored_forecast_or_explains_what_is_missing(self):
        with self.assertRaisesRegex(ValueError, "2030-01-15 기상예보"):
            self.model.predict_one(self.rows[:14])
        given = self.model.predict_one(self.rows[:14], POINT)
        weather.save_live({"2030-01-15": POINT})
        self.assertEqual(self.model.predict_one(self.rows[:14]), given)

    def test_saved_forecast_is_never_overwritten(self):
        weather.save_live({"2030-01-15": POINT})
        weather.save_live({"2030-01-15": {**POINT, "forecast_radiation": 1.0}})
        self.assertEqual(weather.lookup("2030-01-15T00:00:00"), POINT)

    def test_bundles_with_and_without_forecast_both_load(self):
        cases = [
            (SolarScaler().fit(self.rows), FEATURE_COLUMNS),
            (self.scaler, ALL_FEATURES),
        ]
        for scaler, columns in cases:
            model = build_daily_residual(len(columns))
            directory = self.root / str(len(columns))
            save_bundle(model, scaler, {}, directory)
            restored, metadata = model_loader.read_bundle(directory)
            self.assertEqual(metadata["feature_columns"], columns)
            self.assertEqual(restored.features, columns)
            self.assertEqual(restored.uses_forecast, columns is ALL_FEATURES)
            loaded = model_loader.LoadedModel(model, restored, "test")
            # 보정값이 0이면 두 모델 모두 전날 발전량을 그대로 예측한다.
            self.assertAlmostEqual(
                loaded.predict_one(self.rows[:14], POINT), 13.0, places=4
            )
        self.assertEqual(
            build_model(n_features=len(ALL_FEATURES)).input_shape, (None, 14, 18)
        )

    def test_api_accepts_target_forecast_and_rejects_missing_or_invalid(self):
        with (
            patch.object(model_loader, "_model_cache", self.model),
            patch.object(
                forecasts, "now_kst", return_value=datetime(2030, 1, 15, 0, 5)
            ),
            patch.object(
                app.state, "forecast_db_path", self.root / "f.db", create=True
            ),
            patch.object(app.state, "request_log_path", self.root / "r", create=True),
            TestClient(app) as client,
        ):
            body = {"sequence": self.rows[:14]}
            missing = client.post("/predict", json=body)
            self.assertEqual(missing.status_code, 422)
            self.assertIn("기상예보", missing.json()["detail"])
            bad = {**body, "target_forecast": {**POINT, "forecast_cloud_cover": 50}}
            self.assertEqual(client.post("/predict", json=bad).status_code, 422)
            good = client.post("/predict", json={**body, "target_forecast": POINT})
            self.assertEqual(good.status_code, 200, good.text)

    def test_preview_prefers_latest_window_that_has_a_forecast(self):
        from serving_app.routers import data

        with (
            patch.object(data, "current_dataset") as current,
            TestClient(app) as client,
        ):
            current.return_value = (Path("a.csv"), self.rows)
            example = client.get("/data/preview").json()["example"]
            self.assertEqual(example["sequence"][-1]["timestamp"][:10], "2030-02-09")
            self.assertNotIn("target_forecast", example)
            weather.save_live({"2030-02-01": POINT})
            example = client.get("/data/preview").json()["example"]
            self.assertEqual(example["sequence"][-1]["timestamp"][:10], "2030-01-31")
            self.assertEqual(example["target_forecast"], POINT)

    def test_open_meteo_responses_are_converted_and_gaps_dropped(self):
        names = [source for source, _, _ in weather.SOURCES.values()]
        daily = {name: [10, 10] for name in names} | {
            "time": ["2030-01-15", "2030-01-16"],
            "cloud_cover_mean": [78, 50],
            "shortwave_radiation_sum": [5.2, None],
        }
        with patch.object(weather, "_request", return_value=[{"daily": daily}]):
            points = weather.fetch_daily("2030-01-15", "2030-01-16")
        self.assertEqual(list(points), ["2030-01-15"])
        self.assertEqual(points["2030-01-15"]["forecast_cloud_cover"], 7.8)

        hours = [f"2030-01-{d}T{h:02d}:00" for d in (15, 16) for h in range(24)]
        hourly = {
            f"{name}_previous_day1": [50.0] * 48
            for name in (
                "temperature_2m",
                "relative_humidity_2m",
                "wind_speed_10m",
                "cloud_cover",
                "shortwave_radiation",
            )
        }
        hourly["shortwave_radiation_previous_day1"][:24] = [100.0] * 24
        hourly["cloud_cover_previous_day1"][30] = None
        with patch.object(
            weather, "_request", return_value=[{"hourly": {"time": hours, **hourly}}]
        ):
            points = weather.fetch_day_ahead("2030-01-15", "2030-01-16")
        self.assertEqual(list(points), ["2030-01-15"])
        self.assertAlmostEqual(points["2030-01-15"]["forecast_radiation"], 8.64)
        self.assertEqual(points["2030-01-15"]["forecast_cloud_cover"], 5.0)

    def test_long_periods_are_split_without_gaps_or_overlap(self):
        chunks = weather.date_chunks("2024-01-01", "2024-12-31")
        self.assertEqual(chunks[0], ("2024-01-01", "2024-03-30"))
        self.assertEqual(chunks[-1][1], "2024-12-31")
        for (_, end), (start, _) in zip(chunks, chunks[1:], strict=False):
            self.assertEqual(weather.next_day(end), start)
        self.assertEqual(
            weather.date_chunks("2024-01-01", "2024-01-01", 1),
            [("2024-01-01", "2024-01-01")],
        )
        with self.assertRaises(ValueError):
            weather.date_chunks("2024-01-02", "2024-01-01")

    def test_temporary_failures_are_retried_but_bad_requests_are_not(self):
        import requests

        bad = requests.HTTPError(response=Mock(status_code=400))
        with patch.object(weather.time, "sleep") as sleep:
            fetch = Mock(side_effect=[requests.Timeout(), {"ok": 1}])
            self.assertEqual(weather.with_retry(fetch, "a"), {"ok": 1})
            self.assertEqual(sleep.call_count, 1)
            fetch = Mock(side_effect=bad)
            with self.assertRaises(requests.HTTPError):
                weather.with_retry(fetch)
            self.assertEqual(fetch.call_count, 1)

    def test_download_saves_each_part_and_resumes(self):
        sys.path.insert(0, str(Path(weather.__file__).parents[1] / "scripts"))
        import fetch_weather_forecast as script
        import requests

        def days(start, end, url, points=None):
            return {day: POINT for day, _ in weather.date_chunks(start, end, 1)}

        period = ["--start", "2030-01-01", "--end", "2030-04-30"]
        failing = [days("2030-01-01", "2030-03-31", ""), requests.Timeout()]
        with (
            patch.object(weather, "fetch_daily", side_effect=failing),
            patch.object(weather, "with_retry", side_effect=lambda f, *a: f(*a)),
            self.assertRaises(requests.Timeout),
        ):
            script.main(period)
        self.assertEqual(len(weather.read_csv(self.live)), 90)
        with patch.object(weather, "fetch_daily", side_effect=days) as fetch:
            script.main(period)
        # 한 지점은 남은 한 구간, 6개 지점 평균은 두 구간을 받는다.
        requested = [(c.args[0], len(c.args[3])) for c in fetch.call_args_list]
        self.assertEqual(
            requested, [("2030-04-01", 1), ("2030-01-01", 6), ("2030-04-01", 6)]
        )
        self.assertEqual(len(weather.read_csv(self.live)), 120)
        self.assertEqual(len(weather.read_csv(weather.LIVE_REGION_CSV)), 120)

    def test_region_average_requires_every_point(self):
        def response(radiation):
            daily = {source: [10, 10] for source, _, _ in weather.SOURCES.values()}
            return {
                "daily": daily
                | {
                    "time": ["2030-01-15", "2030-01-16"],
                    "shortwave_radiation_sum": radiation,
                }
            }

        answers = [response([6, 6]), response([12, None])]
        with patch.object(weather, "_request", return_value=answers):
            points = weather.fetch_daily("2030-01-15", "2030-01-16", points=(1, 2))
        self.assertEqual(list(points), ["2030-01-15"])
        self.assertEqual(points["2030-01-15"]["forecast_radiation"], 9.0)
        self.assertEqual(len(weather.read_csv(weather.REGION_CSV)), 2192)

    def test_scheduler_fetches_today_once_and_waits_when_unavailable(self):
        (self.root / "solar_a.csv").write_bytes(csv_bytes(self.rows[:14]))
        db = self.root / "f.db"
        with (
            patch.object(model_loader, "_model_cache", self.model),
            patch("data.storage.UPLOAD_DIR", str(self.root)),
            patch.object(
                forecasts, "now_kst", return_value=datetime(2030, 1, 15, 0, 5)
            ),
            patch.object(weather, "fetch_daily", side_effect=OSError("offline")) as get,
        ):
            self.assertEqual(
                scheduler.issue_forecast(db)["status"], "waiting_for_weather"
            )
            get.side_effect = None
            get.return_value = {"2030-01-15": POINT}
            self.assertEqual(scheduler.issue_forecast(db)["status"], "issued")
            self.assertEqual(scheduler.issue_forecast(db)["status"], "already_issued")
        self.assertEqual(get.call_count, 2)
        self.assertEqual(get.call_args.args, ("2030-01-15", "2030-01-15"))


class ModelForecastTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_model_is_sent_only_when_chosen(self):
        with patch.object(weather, "_request", return_value=[]) as request:
            with patch.object(weather, "_average", return_value={}):
                weather.fetch_day_ahead("2024-01-01", "2024-01-01")
                weather.fetch_day_ahead("2024-01-01", "2024-01-01", model="gfs_global")
        default, chosen = request.call_args_list
        self.assertNotIn("models", default.kwargs)
        self.assertEqual(chosen.kwargs["models"], "gfs_global")

    def test_collection_resumes_and_skips_saved_chunks(self):
        from scripts import fetch_model_forecasts as script

        def fetch(start, end, points, model):
            return {start: POINT, end: POINT}

        with patch.object(weather, "fetch_day_ahead", side_effect=fetch) as called:
            for _ in range(2):
                count = script.collect("a", "2024-01-01", "2024-01-02", self.root)
        self.assertEqual((count, called.call_count), (2, 1))


if __name__ == "__main__":
    unittest.main()
