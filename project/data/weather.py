"""예측 대상일의 기상예보. 관측 기상과 섞지 않도록 forecast_ 컬럼으로 분리한다.

Weather data by Open-Meteo.com (CC BY 4.0).
"""

import csv
import math
import os
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

LATITUDE, LONGITUDE = 33.45, 126.55
FORECAST_CSV = Path(__file__).resolve().parent / "weather" / "jeju_forecast_daily.csv"
# 새로 받은 예보는 저장소 파일을 고치지 않고 실행 폴더에 쌓는다.
LIVE_CSV = Path(__file__).resolve().parents[1] / "runtime" / "weather_forecast.csv"
# 컬럼: (Open-Meteo 일별 변수, 저장 단위로 바꾸는 배율, 허용 범위)
SOURCES = {
    "forecast_temperature": ("temperature_2m_mean", 1, (-40, 50)),
    "forecast_humidity": ("relative_humidity_2m_mean", 1, (0, 100)),
    "forecast_wind_speed": ("wind_speed_10m_mean", 1, (0, 80)),
    "forecast_cloud_cover": ("cloud_cover_mean", 0.1, (0, 10)),
    "forecast_radiation": ("shortwave_radiation_sum", 1, (0, 45)),
}
FORECAST_COLUMNS = list(SOURCES)
# 같은 날씨라도 설비가 늘면 발전량이 커지므로 설비용량과 곱한 값을 함께 쓴다.
FORECAST_FEATURES = FORECAST_COLUMNS + [f"{c}_x_capacity" for c in FORECAST_COLUMNS]
LIVE_URL = "https://api.open-meteo.com/v1/forecast"
HISTORICAL_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
DAY_AHEAD_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
CHUNK_DAYS = 90
_cache = {}
_write_lock = threading.Lock()


def validate_point(point: dict) -> dict:
    result = {}
    for column, (_, _, (low, high)) in SOURCES.items():
        value = float(point[column])
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{column}: {low}~{high} 범위의 값이어야 합니다")
        result[column] = value
    return result


def read_csv(path: Path) -> dict[str, dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return {row["date"]: validate_point(row) for row in csv.DictReader(stream)}


def _cached(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    stamp = path.stat().st_mtime_ns
    if _cache.get(path, (None,))[0] != stamp:
        _cache[path] = (stamp, read_csv(path))
    return _cache[path][1]


def lookup(timestamp) -> dict | None:
    """날짜의 예보. 학습에 쓴 저장소 파일을 새로 받은 예보보다 우선한다."""
    day = str(timestamp)[:10]
    return _cached(FORECAST_CSV).get(day) or _cached(LIVE_CSV).get(day)


def feature_vector(point: dict, capacity_mw: float) -> list[float]:
    values = [float(point[column]) for column in FORECAST_COLUMNS]
    return values + [value * float(capacity_mw) for value in values]


def date_chunks(start: str, end: str, days: int = CHUNK_DAYS) -> list[tuple[str, str]]:
    """긴 기간을 한 번에 요청하면 시간이 초과되므로 days일씩 나눈다."""
    first = datetime.fromisoformat(start).date()
    last = datetime.fromisoformat(end).date()
    if first > last:
        raise ValueError("시작 날짜가 종료 날짜보다 늦습니다")
    chunks = []
    while first <= last:
        until = min(first + timedelta(days=days - 1), last)
        chunks.append((first.isoformat(), until.isoformat()))
        first = until + timedelta(days=1)
    return chunks


def with_retry(fetch, *args, attempts: int = 4, wait: float = 15):
    """일시적인 통신 오류는 간격을 늘려 다시 시도한다. 잘못된 요청은 바로 멈춘다."""
    import requests

    for attempt in range(1, attempts + 1):
        try:
            return fetch(*args)
        except requests.RequestException as exc:
            status = getattr(exc.response, "status_code", None)
            temporary = status is None or status == 429 or status >= 500
            if not temporary or attempt == attempts:
                raise
            time.sleep(wait * attempt)


def _request(url: str, start: str, end: str, **params) -> dict:
    import requests

    response = requests.get(
        url,
        params={
            "latitude": LATITUDE,
            "longitude": LONGITUDE,
            "start_date": start,
            "end_date": end,
            "wind_speed_unit": "ms",
            "timezone": "Asia/Seoul",
            **params,
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def fetch_daily(start: str, end: str, url: str = LIVE_URL) -> dict[str, dict]:
    """일별 예보. 값이 하나라도 없는 날짜는 채우지 않고 제외한다."""
    daily = _request(url, start, end, daily=",".join(s[0] for s in SOURCES.values()))[
        "daily"
    ]
    result = {}
    for i, day in enumerate(daily["time"]):
        raw = {column: daily[name][i] for column, (name, _, _) in SOURCES.items()}
        if None not in raw.values():
            result[day] = validate_point(
                {c: round(v * SOURCES[c][1], 4) for c, v in raw.items()}
            )
    return result


def fetch_day_ahead(start: str, end: str) -> dict[str, dict]:
    """24시간 전에 발표된 예보를 일별로 집계한다. 24시간이 모두 있어야 한다."""
    names = {
        "forecast_temperature": "temperature_2m",
        "forecast_humidity": "relative_humidity_2m",
        "forecast_wind_speed": "wind_speed_10m",
        "forecast_cloud_cover": "cloud_cover",
        "forecast_radiation": "shortwave_radiation",
    }
    hourly = _request(
        DAY_AHEAD_URL,
        start,
        end,
        hourly=",".join(f"{name}_previous_day1" for name in names.values()),
    )["hourly"]
    days = {}
    for i, stamp in enumerate(hourly["time"]):
        days.setdefault(stamp[:10], []).append(i)
    result = {}
    for day, indexes in days.items():
        point = {}
        for column, name in names.items():
            values = [hourly[f"{name}_previous_day1"][i] for i in indexes]
            if len(values) != 24 or None in values:
                break
            # W/m²의 시간 평균을 하루 합계 MJ/m²로, 나머지는 하루 평균으로 바꾼다.
            point[column] = (
                sum(values) * 3600 / 1e6
                if column == "forecast_radiation"
                else sum(values) / 24 * SOURCES[column][1]
            )
        else:
            result[day] = validate_point(point)
    return result


def write_csv(path: Path, points: dict[str, dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, ["date", *FORECAST_COLUMNS], lineterminator="\n"
        )
        writer.writeheader()
        for day in sorted(points):
            writer.writerow({"date": day, **points[day]})
    os.replace(temporary, path)


def save_live(points: dict[str, dict]) -> None:
    """이미 저장한 예보는 바꾸지 않아 나중에 같은 입력을 재현할 수 있게 한다."""
    with _write_lock:
        write_csv(LIVE_CSV, {**points, **_cached(LIVE_CSV)})


def ensure(timestamp) -> dict | None:
    """저장된 예보가 없으면 오늘 예보를 받아 저장한다."""
    day = str(timestamp)[:10]
    if (point := lookup(day)) is None:
        save_live(fetch_daily(day, day))
        point = lookup(day)
    return point


def next_day(timestamp) -> str:
    day = datetime.fromisoformat(str(timestamp)[:10]) + timedelta(days=1)
    return day.date().isoformat()
