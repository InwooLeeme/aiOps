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

# 기본 모델과 원인 진단은 북부 한 지점, 예비 모델은 제주 6개 지점의 평균을 쓴다.
SINGLE_POINT = ((33.45, 126.55),)
REGION_POINTS = (
    *SINGLE_POINT,
    (33.25, 126.56),  # 서귀포
    (33.39, 126.88),  # 성산
    (33.38, 126.27),  # 한림
    (33.52, 126.80),  # 구좌
    (33.24, 126.30),  # 대정
)
FORECAST_CSV = Path(__file__).resolve().parent / "weather" / "jeju_forecast_daily.csv"
# 새로 받은 예보는 저장소 파일을 고치지 않고 실행 폴더에 쌓는다.
LIVE_CSV = Path(__file__).resolve().parents[1] / "runtime" / "weather_forecast.csv"
REGION_CSV = FORECAST_CSV.with_name("jeju_region_forecast_daily.csv")
# 24시간 전에 발표된 예보. 학습에는 쓰지 않고 감지 기준을 정할 때만 쓴다.
DAY_AHEAD_REGION_CSV = FORECAST_CSV.with_name("jeju_region_day_ahead_2024.csv")
LIVE_REGION_CSV = LIVE_CSV.with_name("weather_region_forecast.csv")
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


def lookup_region(timestamp) -> dict | None:
    """제주 6개 지점 평균 예보."""
    day = str(timestamp)[:10]
    return _cached(REGION_CSV).get(day) or _cached(LIVE_REGION_CSV).get(day)


def lookup_day_ahead(timestamp) -> dict | None:
    return _cached(DAY_AHEAD_REGION_CSV).get(str(timestamp)[:10])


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


def _request(url: str, start: str, end: str, points, **params) -> list[dict]:
    """지점 순서대로 응답을 돌려준다. 한 지점이면 API가 목록이 아닌 객체를 준다."""
    import requests

    response = requests.get(
        url,
        params={
            "latitude": ",".join(str(latitude) for latitude, _ in points),
            "longitude": ",".join(str(longitude) for _, longitude in points),
            "start_date": start,
            "end_date": end,
            "wind_speed_unit": "ms",
            "timezone": "Asia/Seoul",
            **params,
        },
        timeout=90,
    )
    response.raise_for_status()
    body = response.json()
    responses = body if isinstance(body, list) else [body]
    if len(responses) != len(points):
        raise ValueError("요청한 지점 수와 예보 응답 수가 다릅니다")
    return responses


def _average(per_point: list[dict[str, dict]]) -> dict[str, dict]:
    """모든 지점의 예보가 있는 날만 평균한다."""
    days = set.intersection(*(set(point) for point in per_point))
    return {
        day: validate_point(
            {
                column: round(
                    sum(point[day][column] for point in per_point) / len(per_point), 4
                )
                for column in FORECAST_COLUMNS
            }
        )
        for day in sorted(days)
    }


def _daily_points(daily: dict) -> dict[str, dict]:
    result = {}
    for i, day in enumerate(daily["time"]):
        raw = {column: daily[name][i] for column, (name, _, _) in SOURCES.items()}
        if None not in raw.values():
            result[day] = {c: v * SOURCES[c][1] for c, v in raw.items()}
    return result


def fetch_daily(
    start: str, end: str, url: str = LIVE_URL, points=SINGLE_POINT
) -> dict[str, dict]:
    """일별 예보. 값이 하나라도 없는 날짜는 채우지 않고 제외한다."""
    names = ",".join(source for source, _, _ in SOURCES.values())
    responses = _request(url, start, end, points, daily=names)
    return _average([_daily_points(r["daily"]) for r in responses])


def _day_ahead_points(hourly: dict, names: dict) -> dict[str, dict]:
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
            result[day] = point
    return result


def fetch_day_ahead(
    start: str, end: str, points=SINGLE_POINT, model: str | None = None
) -> dict[str, dict]:
    """24시간 전에 발표된 예보를 일별로 집계한다. 24시간이 모두 있어야 한다.

    model을 생략하면 Open-Meteo가 지점마다 고른 기상 모델을 쓴다.
    """
    names = {
        "forecast_temperature": "temperature_2m",
        "forecast_humidity": "relative_humidity_2m",
        "forecast_wind_speed": "wind_speed_10m",
        "forecast_cloud_cover": "cloud_cover",
        "forecast_radiation": "shortwave_radiation",
    }
    variables = ",".join(f"{name}_previous_day1" for name in names.values())
    chosen = {"models": model} if model else {}
    responses = _request(DAY_AHEAD_URL, start, end, points, hourly=variables, **chosen)
    return _average([_day_ahead_points(r["hourly"], names) for r in responses])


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
    # 연달아 저장하면 수정 시각이 같을 수 있어 시각만으로는 변경을 알 수 없다.
    _cache.pop(path, None)


def _save_new(path: Path, points: dict[str, dict]) -> None:
    """이미 저장한 예보는 바꾸지 않아 나중에 같은 입력을 재현할 수 있게 한다."""
    with _write_lock:
        write_csv(path, {**points, **_cached(path)})


def save_live(points: dict[str, dict]) -> None:
    _save_new(LIVE_CSV, points)


def save_live_region(points: dict[str, dict]) -> None:
    _save_new(LIVE_REGION_CSV, points)


def ensure(timestamp) -> dict | None:
    """저장된 예보가 없으면 오늘 예보를 받아 저장한다."""
    day = str(timestamp)[:10]
    if (point := lookup(day)) is None:
        save_live(fetch_daily(day, day))
        point = lookup(day)
    return point


def ensure_region(timestamp) -> dict | None:
    day = str(timestamp)[:10]
    if (point := lookup_region(day)) is None:
        save_live_region(fetch_daily(day, day, points=REGION_POINTS))
        point = lookup_region(day)
    return point


def next_day(timestamp) -> str:
    day = datetime.fromisoformat(str(timestamp)[:10]) + timedelta(days=1)
    return day.date().isoformat()
