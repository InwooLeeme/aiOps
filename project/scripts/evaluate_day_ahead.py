"""하루 전에 발표된 예보로 2024년 성능을 다시 평가합니다.

학습용 예보는 발표 직후의 값이라 실제 하루 전 예보보다 정확할 수 있습니다. 같은 모델과
같은 날짜에서 두 예보의 오차를 비교합니다. 받은 예보는 runtime에 저장해 재사용합니다.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import weather
from data.daily_features import load_rows, sample_windows

DATA = Path(__file__).resolve().parents[1] / "data"


def day_ahead(path: Path, points) -> dict[str, dict]:
    if not path.is_file():
        result = {}
        for start, end in weather.date_chunks("2024-01-01", "2024-12-31"):
            result |= weather.with_retry(weather.fetch_day_ahead, start, end, points)
            print(f"{path.stem}: {start} ~ {end} 예보 받음", file=sys.stderr)
        if not result:
            raise SystemExit("하루 전 예보를 받지 못했습니다")
        weather.write_csv(path, result)
    return weather.read_csv(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    runtime = DATA.parent / "runtime"
    parser.add_argument("--csv", type=Path, default=runtime / "day_ahead_2024.csv")
    parser.add_argument(
        "--region-csv", type=Path, default=runtime / "day_ahead_region_2024.csv"
    )
    args = parser.parse_args(argv)
    single = day_ahead(args.csv, weather.SINGLE_POINT)
    region = day_ahead(args.region_csv, weather.REGION_POINTS)

    from serving_app import fallback
    from serving_app.config import BASE_EPOCHS
    from serving_app.model_loader import LoadedModel
    from serving_app.train_and_register import _train, evaluate_predictions

    rows = load_rows(DATA / "aggregated" / "jeju_solar_daily_2019_2024.csv")
    keras_model, prepared, metadata, _ = _train(rows, BASE_EPOCHS)
    model = LoadedModel(
        keras_model, prepared["scaler"], "evaluation", metadata=metadata
    )
    backup = fallback.FallbackModel.from_metadata(metadata)
    windows = {t["timestamp"]: w for w, t in sample_windows(rows)}
    answers = [
        r["timestamp"]
        for r in rows
        if r["timestamp"][:4] == "2024" and r["generation_mwh"] is not None
    ]
    actual = {r["timestamp"]: r["generation_mwh"] for r in rows}

    def score(predicted: dict) -> dict:
        stamps = sorted(predicted)
        scores = evaluate_predictions(
            [actual[s] for s in stamps], [predicted[s] for s in stamps], stamps
        )
        scores.pop("monthly")
        return scores

    result = {"selected_candidate": metadata["selected_candidate"]}
    for name, find, find_region in (
        ("training_forecast", weather.lookup, weather.lookup_region),
        ("day_ahead_forecast", lambda s: single[s[:10]], lambda s: region[s[:10]]),
    ):
        main_days, gap_days = {}, {}
        for stamp in answers:
            if stamp in windows:
                forecast = find_region(stamp) if model.regional else find(stamp)
                main_days[stamp] = model.predict_one(windows[stamp], forecast)
            elif capacity := fallback.latest_capacity(rows, stamp):
                level = backup.level(rows, stamp)
                gap_days[stamp] = backup.predict(
                    stamp, capacity, find_region(stamp), level
                )
        result[name] = {
            "main_model": score(main_days),
            "fallback_days": score(gap_days),
            "all_days": score({**main_days, **gap_days}),
        }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
