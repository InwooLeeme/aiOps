"""시간별 예측에 쓸 예보를 받습니다.

project/runtime/hourly_forecasts/에 제주 6개 지점 평균을 저장합니다.
- training.csv: 2019~2023년 학습용. 발표 직후의 값을 이어 붙인 과거 예보
- 기상 모델별 파일: 2024~2025년 평가용. 24시간 전과 48시간 전에 계산한 예보

90일씩 받을 때마다 저장하며, 중단되면 같은 명령으로 이어 받습니다.

    uv run python project/scripts/fetch_hourly_forecasts.py
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import requests

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from data import weather
from data.submission import OFFSETS

OUTPUT = PROJECT / "runtime" / "hourly_forecasts"
VARIABLES = {
    "temperature": "temperature_2m",
    "humidity": "relative_humidity_2m",
    "wind_speed": "wind_speed_10m",
    "cloud_cover": "cloud_cover",
    "radiation": "shortwave_radiation",
}
PREVIOUS = {
    f"{name}_day{offset}": f"{variable}_previous_day{offset}"
    for offset in OFFSETS
    for name, variable in VARIABLES.items()
}
# 파일 이름: (주소, 기상 모델, 받을 변수, 시작, 끝)
SOURCES = {
    "training": (
        weather.HISTORICAL_URL,
        None,
        VARIABLES,
        "2019-01-01",
        "2023-12-31",
    ),
    **{
        name: (weather.DAY_AHEAD_URL, model, PREVIOUS, "2024-01-01", "2025-12-31")
        for name, model in (
            ("best_match", None),
            ("ecmwf_ifs025", "ecmwf_ifs025"),
            ("icon_global", "icon_global"),
        )
    },
}


def region_average(responses: list[dict], variables: dict) -> dict[str, dict]:
    """모든 지점의 값이 있는 시각만 평균한다. 없는 값은 채우지 않고 비워 둔다."""
    hourly = [response["hourly"] for response in responses]
    result = {}
    for i, stamp in enumerate(hourly[0]["time"]):
        if any(point["time"][i] != stamp for point in hourly):
            raise ValueError("지점마다 예보 시각이 다릅니다")
        row = {}
        for column, variable in variables.items():
            values = [point[variable][i] for point in hourly]
            row[column] = (
                None if None in values else round(sum(values) / len(values), 4)
            )
        result[stamp] = row
    return result


def read(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as stream:
        return {
            row.pop("time"): {k: float(v) if v else None for k, v in row.items()}
            for row in csv.DictReader(stream)
        }


def write(path: Path, rows: dict[str, dict], columns) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ["time", *columns], lineterminator="\n")
        writer.writeheader()
        for stamp in sorted(rows):
            writer.writerow({"time": stamp, **rows[stamp]})
    os.replace(temporary, path)


def collect(name: str, directory: Path) -> dict[str, dict]:
    url, model, variables, start, end = SOURCES[name]
    path = directory / f"{name}.csv"
    saved = read(path)
    chosen = {"models": model} if model else {}
    for first, last in weather.date_chunks(start, end):
        if f"{first}T00:00" in saved and f"{last}T23:00" in saved:
            continue
        responses = weather.with_retry(
            lambda a, b: weather._request(
                url,
                a,
                b,
                weather.REGION_POINTS,
                hourly=",".join(variables.values()),
                **chosen,
            ),
            first,
            last,
        )
        saved |= region_average(responses, variables)
        write(path, saved, variables)
        print(f"{name} {first} ~ {last} 받음", flush=True)
    return saved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=SOURCES, default=list(SOURCES))
    args = parser.parse_args(argv)
    summary = {}
    for name in args.only:
        try:
            rows = collect(name, OUTPUT)
            complete = sum(None not in row.values() for row in rows.values())
            summary[name] = f"{len(rows):,}시간 중 {complete:,}시간 완전"
        except (requests.RequestException, ValueError, KeyError) as exc:
            summary[name] = f"받지 못함: {exc}"
    print("\n결과")
    for name, text in summary.items():
        print(f"  {name}: {text}")
    print(f"저장 위치: {OUTPUT}")


if __name__ == "__main__":
    main()
