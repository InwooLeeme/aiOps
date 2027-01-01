"""기상 모델별로 24시간 전에 발표된 예보를 받습니다. 여러 모델 평균을 시험할 때 씁니다.

제주 6개 지점 평균을 모델마다 project/runtime/model_forecasts/에 저장합니다.
90일씩 받을 때마다 저장하며, 중단되면 같은 명령으로 이어 받습니다.

    uv run python project/scripts/fetch_model_forecasts.py
"""

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import requests

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from data import weather

OUTPUT = PROJECT / "runtime" / "model_forecasts"
MODELS = ("ecmwf_ifs025", "gfs_global", "icon_global", "jma_gsm", "kma_gdps")


def missing(saved: dict, start: str, end: str) -> bool:
    """구간 안에 아직 받지 않은 날이 있는지."""
    day, last = date.fromisoformat(start), date.fromisoformat(end)
    while day <= last:
        if day.isoformat() not in saved:
            return True
        day += timedelta(days=1)
    return False


def collect(model: str, start: str, end: str, directory: Path) -> int:
    path = directory / f"{model}.csv"
    saved = weather.read_csv(path) if path.is_file() else {}
    for first, last in weather.date_chunks(start, end):
        if not missing(saved, first, last):
            continue
        points = weather.with_retry(
            lambda a, b: weather.fetch_day_ahead(
                a, b, weather.REGION_POINTS, model=model
            ),
            first,
            last,
        )
        saved |= points
        weather.write_csv(path, saved)
        print(f"{model} {first} ~ {last}: {len(points)}일", flush=True)
    return len(saved)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--models", nargs="+", default=MODELS)
    args = parser.parse_args(argv)
    counts = {}
    for model in args.models:
        try:
            counts[model] = collect(model, args.start, args.end, OUTPUT)
        except (requests.RequestException, ValueError, KeyError) as exc:
            # 제공하지 않는 모델이나 변수가 있어도 나머지는 받는다.
            counts[model] = f"받지 못함: {exc}"
    print("\n모델별로 받은 날 수")
    for model, count in counts.items():
        print(f"  {model}: {count}")
    print(f"저장 위치: {OUTPUT}")


if __name__ == "__main__":
    main()
