"""저장된 2025년 재생 결과와 지역 모델의 가중치를 데모용 JSON으로 바꿉니다.

저장소 루트에서 실행합니다. project/replay/results의 기록을 그대로 옮깁니다.

    uv run python demo/scripts/build_data.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project"))

from data import weather  # noqa: E402
from data.daily_features import load_rows  # noqa: E402
from serving_app.fallback import FallbackModel, latest_capacity  # noqa: E402
from serving_app.train_and_register import _train_fallback  # noqa: E402

RESULTS = ROOT / "project/replay/results"
OUTPUT = ROOT / "demo/src/data"
RUNS = {
    "normal": "current/normal",
    "incidents": "current/incidents",
    "rollback": "auto-rollback/normal",
}


def compact(day: dict) -> dict:
    """화면에 쓰는 값만 남긴다. 없는 값은 생략한다."""
    result = {
        "date": day["date"],
        "actual": day["actual"],
        "predicted": day["predicted"],
        "kind": day["kind"],
        "model": day["model_version"],
        "issuedAt": day["issued_at"],
        "upload": day["upload"],
    }
    if day["bad_uploads"]:
        result["badUploads"] = len(day["bad_uploads"])
    if day["crash"]:
        result["restartSeconds"] = day["crash"]["restart_seconds"]
    if evaluation := day["evaluation"]:
        result["evaluation"] = {
            "degraded": evaluation["status"] == "performance_degraded",
            "wape": evaluation["wape_pct"],
            "threshold": evaluation["threshold"],
            "cause": evaluation["cause"],
            "retraining": evaluation["retraining"],
            "promoted": evaluation["promoted_version"],
        }
    return {k: v for k, v in result.items() if v is not None}


def run(path: str) -> dict:
    source = json.loads((RESULTS / f"{path}.json").read_text("utf-8"))
    summary = source["summary"]
    return {
        "incidents": source["incidents"],
        "summary": {
            "issued": summary["issued"],
            "rmse": summary["accuracy"]["rmse"],
            "wape": summary["accuracy"]["wape_pct"],
            "scored": summary["accuracy"]["n"],
            "persistenceWape": summary["persistence"]["wape_pct"],
            "alertDays": summary["alert_days"],
        },
        "days": [compact(day) for day in source["days"]],
        "alerts": [
            {"date": a["now"][:10], "time": a["now"][11:16], "message": a["message"]}
            for a in source["alerts"]
        ],
    }


def model() -> dict:
    """가중치와, 날짜마다 기록된 예측을 다시 계산하는 데 필요한 입력."""
    past = load_rows(ROOT / "project/data/aggregated/jeju_solar_daily_2019_2024.csv")
    observed = load_rows(ROOT / "project/data/aggregated/jeju_solar_daily_2025.csv")
    saved = _train_fallback(past)
    fitted = FallbackModel.from_metadata({"fallback": saved})
    forecasts = weather.read_csv(
        ROOT / "project/data/weather/jeju_region_day_ahead_2025.csv"
    )
    rows = past + observed
    return {
        "center": saved["center"],
        "scale": saved["scale"],
        "weights": saved["weights"],
        "capacityFactor": saved["capacity_scope"]["factor"],
        "inputs": [
            {
                "date": row["timestamp"][:10],
                "capacity": latest_capacity(rows, row["timestamp"]),
                "level": fitted.level(rows, row["timestamp"]),
                **{
                    name.removeprefix("forecast_"): value
                    for name, value in forecasts[row["timestamp"][:10]].items()
                },
            }
            for row in observed
        ],
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = {**{name: run(path) for name, path in RUNS.items()}, "model": model()}
    for name, value in files.items():
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        (OUTPUT / f"{name}.json").write_text(text + "\n", encoding="utf-8")
        print(name, len(text))


if __name__ == "__main__":
    main()
