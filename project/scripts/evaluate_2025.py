"""모델 개발에 쓰지 않은 2025년 자료와 하루 전 예보로 성능을 평가합니다.

2025년 자료에는 풍속이 없어 2019~2024년 월평균으로 대신합니다. --scope-factor는 2024년
6월 이후 설비용량에 곱할 값입니다. 집계 대상이 바뀌었다는 가설을 시험할 때 씁니다.
"""

import argparse
import json
import sys
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import weather
from data.daily_features import load_rows, sample_windows

DATA = Path(__file__).resolve().parents[1] / "data"
SCOPE_CHANGE = "2024-06-01"


def day_ahead(path: Path) -> dict[str, dict]:
    if not path.is_file():
        points = {}
        for start, end in weather.date_chunks("2025-01-01", "2025-12-31"):
            points |= weather.with_retry(weather.fetch_day_ahead, start, end)
            print(f"{start} ~ {end} 예보 받음", file=sys.stderr, flush=True)
        weather.write_csv(path, points)
    return weather.read_csv(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-factor", type=float, default=1.0)
    parser.add_argument(
        "--csv", type=Path, default=DATA.parent / "runtime" / "day_ahead_2025.csv"
    )
    args = parser.parse_args(argv)
    if not 0 < args.scope_factor <= 1:
        parser.error("--scope-factor는 0보다 크고 1 이하여야 합니다")
    forecasts = day_ahead(args.csv)

    from serving_app.config import BASE_EPOCHS
    from serving_app.model_loader import LoadedModel
    from serving_app.train_and_register import _train, evaluate_predictions

    past = load_rows(DATA / "aggregated" / "jeju_solar_daily_2019_2024.csv")
    keras_model, prepared, _, _ = _train(past, BASE_EPOCHS)
    model = LoadedModel(keras_model, prepared["scaler"], "evaluation")
    monthly_wind = {
        month: fmean(
            r["wind_speed"]
            for r in past
            if r["timestamp"][5:7] == month and r["wind_speed"] is not None
        )
        for month in (f"{m:02d}" for m in range(1, 13))
    }
    rows = past + [
        {**r, "wind_speed": monthly_wind[r["timestamp"][5:7]]}
        for r in load_rows(DATA / "aggregated" / "jeju_solar_daily_2025.csv")
    ]
    rows = [
        {**r, "capacity_mw": r["capacity_mw"] * args.scope_factor}
        if r["timestamp"] >= SCOPE_CHANGE and r["capacity_mw"] is not None
        else r
        for r in rows
    ]
    samples = [(w, t) for w, t in sample_windows(rows) if t["timestamp"] >= "2025"]
    stamps = [t["timestamp"] for _, t in samples]
    actual = [t["generation_mwh"] for _, t in samples]
    predictions = {
        "model": [
            model.predict_one(w, forecasts[t["timestamp"][:10]]) for w, t in samples
        ],
        "persistence": [w[-1]["generation_mwh"] for w, _ in samples],
        "weekly_mean": [fmean(r["generation_mwh"] for r in w[-7:]) for w, _ in samples],
    }
    result = {"scope_factor": args.scope_factor}
    for name, values in predictions.items():
        scores = evaluate_predictions(actual, values, stamps)
        scores.pop("monthly")
        scores["bias_pct"] = (sum(values) - sum(actual)) / sum(actual) * 100
        result[name] = scores
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
