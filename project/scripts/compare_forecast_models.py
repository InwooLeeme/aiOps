"""기상 모델별 예보와 그 평균으로 잰 오차를 비교합니다.

fetch_model_forecasts.py로 받은 24시간 전 예보를 씁니다. 발전량 모델의 가중치는
2022년까지의 자료로 적합한 그대로 두고 입력하는 예보만 바꿉니다.

선택 규칙(실행 전에 고정): 2024~2025년 자료가 모두 있는 예보로 만든 조합 가운데 2024년
RMSE가 가장 낮은 것. 상반기와 하반기 모두 지금 예보보다 낮아야 합니다.
2025년 결과는 --final을 붙일 때만 보여 줍니다.
"""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from data import weather
from data.daily_features import load_rows
from serving_app import fallback
from serving_app.evaluation import wape_pct
from serving_app.train_and_register import _train_fallback

WEATHER = PROJECT / "data" / "weather"
MODELS = PROJECT / "runtime" / "model_forecasts"
CURRENT = "best_match"
CANDIDATES = (CURRENT, "ecmwf_ifs025", "icon_global")


def read_all(directory: Path) -> dict[str, dict]:
    sources = {path.stem: weather.read_csv(path) for path in directory.glob("*.csv")}
    sources[CURRENT] = {
        **weather.read_csv(WEATHER / "jeju_region_day_ahead_2024.csv"),
        **weather.read_csv(WEATHER / "jeju_region_day_ahead_2025.csv"),
    }
    return {name: points for name, points in sources.items() if points}


def average(sources: dict, names) -> dict[str, dict]:
    days = set.intersection(*(set(sources[name]) for name in names))
    return {
        day: {
            column: float(np.mean([sources[name][day][column] for name in names]))
            for column in weather.FORECAST_COLUMNS
        }
        for day in days
    }


def errors(model, rows, points) -> dict[str, tuple[float, float]]:
    data = fallback.samples(
        rows,
        model.reference,
        model.version,
        model.scope,
        lookup=lambda stamp: points.get(str(stamp)[:10]),
    )
    predicted = model.predict_many(data)
    return {
        s.timestamp[:10]: (float(p), s.actual)
        for s, p in zip(data, predicted, strict=True)
    }


def score(result, days) -> dict:
    pairs = np.asarray([result[day] for day in days])
    difference = pairs[:, 0] - pairs[:, 1]
    return {
        "n": len(days),
        "rmse": float(np.sqrt(np.mean(difference**2))),
        "wape_pct": wape_pct(pairs[:, 1], pairs[:, 0]),
        "bias_pct": float(difference.sum() / pairs[:, 1].sum() * 100),
    }


def interval(result, base, days) -> list[float]:
    """14일 묶음 재표집으로 구한 RMSE 차이의 95% 구간."""
    square = {
        name: np.asarray([(r[d][0] - r[d][1]) ** 2 for d in days])
        for name, r in (("new", result), ("base", base))
    }
    random = np.random.default_rng(0)
    count, differences = len(days), []
    for _ in range(4000):
        starts = random.integers(0, count, count // 14 + 1)
        index = ((starts[:, None] + np.arange(14)) % count).ravel()[:count]
        new, old = (np.sqrt(square[name][index].mean()) for name in ("new", "base"))
        differences.append(new - old)
    return [float(v) for v in np.percentile(differences, [2.5, 97.5])]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=MODELS)
    parser.add_argument("--final", action="store_true", help="고른 조합을 2025년으로")
    args = parser.parse_args(argv)
    sources = read_all(args.directory)
    past = load_rows(PROJECT / "data/aggregated/jeju_solar_daily_2019_2024.csv")
    rows = past + load_rows(PROJECT / "data/aggregated/jeju_solar_daily_2025.csv")
    saved = _train_fallback(past)
    model = fallback.FallbackModel.from_metadata({"fallback": saved})
    groups = [
        names
        for size in range(1, len(CANDIDATES) + 1)
        for names in combinations(CANDIDATES, size)
    ]
    results = {names: errors(model, rows, average(sources, names)) for names in groups}
    current = results[(CURRENT,)]
    common = sorted(set.intersection(*(set(r) for r in results.values())))
    days = [d for d in common if d < "2025"]
    halves = ([d for d in days if d < "2024-07"], [d for d in days if d >= "2024-07"])
    table = []
    for names, result in results.items():
        half = [score(result, part)["rmse"] for part in halves]
        base = [score(current, part)["rmse"] for part in halves]
        table.append(
            {
                "forecasts": names,
                **score(result, days),
                "halves": half,
                "better_in_both": all(h < b for h, b in zip(half, base, strict=True)),
                "difference_95": interval(result, current, days),
            }
        )
    table.sort(key=lambda row: row["rmse"])
    chosen = next((row["forecasts"] for row in table if row["better_in_both"]), None)
    print(f"2024년 {days[0]} ~ {days[-1]}")
    for row in table:
        print(json.dumps(row, ensure_ascii=False))
    print("선택:", chosen)
    if args.final and chosen:
        final = [d for d in common if d >= "2025"]
        for names in ((CURRENT,), chosen):
            print("2025년", names, json.dumps(score(results[names], final)))
        print("차이 95% 구간:", interval(results[chosen], current, final))


if __name__ == "__main__":
    main()
