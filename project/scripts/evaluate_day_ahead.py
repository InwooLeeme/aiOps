"""하루 전에 발표된 예보로 2024년 성능을 다시 평가합니다.

학습용 예보는 발표 직후의 값이라 실제 하루 전 예보보다 정확할 수 있습니다. 같은 모델과
같은 날짜에서 두 예보의 오차를 비교합니다. 받은 예보는 --csv에 저장해 재사용합니다.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import weather
from data.daily_features import load_rows, sample_windows

DATA = Path(__file__).resolve().parents[1] / "data"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv", type=Path, default=DATA.parent / "runtime" / "day_ahead_2024.csv"
    )
    args = parser.parse_args(argv)
    if not args.csv.is_file():
        points = {}
        for month in range(1, 13):
            last = 31 if month in (1, 3, 5, 7, 8, 10, 12) else 30
            last = 29 if month == 2 else last
            points |= weather.fetch_day_ahead(
                f"2024-{month:02d}-01", f"2024-{month:02d}-{last}"
            )
        if not points:
            raise SystemExit("하루 전 예보를 받지 못했습니다")
        weather.write_csv(args.csv, points)
    day_ahead = weather.read_csv(args.csv)

    from serving_app.config import BASE_EPOCHS
    from serving_app.model_loader import LoadedModel
    from serving_app.train_and_register import _train, evaluate_predictions

    rows = load_rows(DATA / "aggregated" / "jeju_solar_daily_2019_2024.csv")
    keras_model, prepared, metadata, _ = _train(rows, BASE_EPOCHS)
    model = LoadedModel(keras_model, prepared["scaler"], "evaluation")
    samples = [
        (window, target)
        for window, target in sample_windows(rows)
        if target["timestamp"][:4] == "2024"
        and target["timestamp"][:10] in day_ahead
        and weather.lookup(target["timestamp"])
    ]
    truth = [target["generation_mwh"] for _, target in samples]
    stamps = [target["timestamp"] for _, target in samples]
    result = {"selected_candidate": metadata["selected_candidate"]}
    for name, find in (
        ("training_forecast", weather.lookup),
        ("day_ahead_forecast", lambda stamp: day_ahead[stamp[:10]]),
    ):
        predicted = [
            model.predict_one(window, find(target["timestamp"]))
            for window, target in samples
        ]
        scores = evaluate_predictions(truth, predicted, stamps)
        scores.pop("monthly")
        result[name] = scores
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
