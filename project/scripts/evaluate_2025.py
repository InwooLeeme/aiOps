"""모델 개발에 쓰지 않은 2025년 자료와 하루 전 예보로 성능을 평가합니다.

2025년 자료에는 풍속이 없으며 채우지 않고 그대로 씁니다. --scope-factor는 2024년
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
    region = weather.read_csv(DATA / "weather" / "jeju_region_day_ahead_2025.csv")

    from serving_app import fallback
    from serving_app.config import BASE_EPOCHS
    from serving_app.model_loader import LoadedModel
    from serving_app.train_and_register import _train, evaluate_predictions

    past = load_rows(DATA / "aggregated" / "jeju_solar_daily_2019_2024.csv")
    keras_model, prepared, metadata, _ = _train(past, BASE_EPOCHS)
    model = LoadedModel(
        keras_model, prepared["scaler"], "evaluation", metadata=metadata
    )
    main_forecasts = region
    if not model.regional:
        path = DATA.parent / "runtime" / "day_ahead_2025.csv"
        main_forecasts = day_ahead(path, weather.SINGLE_POINT)
    rows = past + load_rows(DATA / "aggregated" / "jeju_solar_daily_2025.csv")
    windows = sample_windows(rows, columns=model.required_columns)
    samples = [(w, t) for w, t in windows if t["timestamp"] >= "2025"]
    if not samples:
        raise SystemExit("선택된 모델에 풍속이 필요해 2025년 자료로 평가할 수 없습니다")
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
