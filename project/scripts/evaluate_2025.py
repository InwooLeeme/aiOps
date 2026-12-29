"""모델 개발에 쓰지 않은 2025년 자료와 하루 전 예보로 성능을 평가합니다.

2025년 자료에는 풍속이 없어 2019~2024년 월평균으로 대신합니다. --scope-factor는 2024년
6월 이후 설비용량에 곱할 값입니다. 생략하면 서비스 설정을 쓰고, 1이면 보정하지 않습니다.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import capacity, weather
from data.daily_features import load_rows, sample_windows

DATA = Path(__file__).resolve().parents[1] / "data"


def day_ahead(path: Path, locations) -> dict[str, dict]:
    if not path.is_file():
        points = {}
        for start, end in weather.date_chunks("2025-01-01", "2025-12-31"):
            points |= weather.with_retry(weather.fetch_day_ahead, start, end, locations)
            print(f"{start} ~ {end} 예보 받음", file=sys.stderr, flush=True)
        weather.write_csv(path, points)
    return weather.read_csv(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-factor", type=float)
    args = parser.parse_args(argv)
    if args.scope_factor is not None:
        os.environ["CAPACITY_SCOPE_FACTOR"] = str(args.scope_factor)
    scope = capacity.configured()
    runtime = DATA.parent / "runtime"
    forecasts = day_ahead(runtime / "day_ahead_2025.csv", weather.SINGLE_POINT)
    region = day_ahead(runtime / "day_ahead_region_2025.csv", weather.REGION_POINTS)

    from serving_app import fallback
    from serving_app.config import BASE_EPOCHS
    from serving_app.model_loader import LoadedModel
    from serving_app.train_and_register import _train, evaluate_predictions

    past = load_rows(DATA / "aggregated" / "jeju_solar_daily_2019_2024.csv")
    keras_model, prepared, metadata, _ = _train(past, BASE_EPOCHS)
    model = LoadedModel(
        keras_model, prepared["scaler"], "evaluation", metadata=metadata
    )
    main_forecasts = region if model.regional else forecasts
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
    samples = [(w, t) for w, t in sample_windows(rows) if t["timestamp"] >= "2025"]
    stamps = [t["timestamp"] for _, t in samples]
    actual = [t["generation_mwh"] for _, t in samples]
    predictions = {
        "model": [
            model.predict_one(w, main_forecasts[t["timestamp"][:10]])
            for w, t in samples
        ],
        "persistence": [w[-1]["generation_mwh"] for w, _ in samples],
        "weekly_mean": [fmean(r["generation_mwh"] for r in w[-7:]) for w, _ in samples],
    }
    backup = fallback.FallbackModel.from_metadata(metadata)
    predictions["fallback_model"] = [
        backup.predict(
            stamp,
            fallback.latest_capacity(rows, stamp),
            region[stamp[:10]],
            backup.level(rows, stamp),
        )
        for stamp in stamps
    ]
    result = {
        "scope_factor": scope.factor,
        "selected_candidate": metadata["selected_candidate"],
    }
    for name, values in predictions.items():
        scores = evaluate_predictions(actual, values, stamps)
        scores.pop("monthly")
        scores["bias_pct"] = (sum(values) - sum(actual)) / sum(actual) * 100
        result[name] = scores
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
