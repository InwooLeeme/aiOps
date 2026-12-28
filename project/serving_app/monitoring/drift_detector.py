"""최근 14일 예측 오차 감시. 성능 저하만으로 개념 드리프트를 단정하지 않는다."""

import math
from datetime import timedelta

from data.daily_features import parse_timestamp

from serving_app.evaluation import wape_pct

WINDOW_SIZE = 14
# 거짓 경보는 승격 게이트가 막지만 놓친 저하는 그대로 남으므로 상위 10%부터 감지한다.
THRESHOLD_PERCENTILE = 90


def rolling_wape(records: list[dict]) -> list[float]:
    """날짜가 연속된 모든 14일 구간의 WAPE. 운영 판정과 같은 구간 규칙을 쓴다."""
    by_day = {parse_timestamp(r["timestamp"]): r for r in records}
    scores = []
    for start in sorted(by_day):
        days = [start + timedelta(days=i) for i in range(WINDOW_SIZE)]
        if all(day in by_day for day in days):
            window = [by_day[day] for day in days]
            score = wape_pct(
                [r["actual"] for r in window], [r["predicted"] for r in window]
            )
            if score is not None:
                scores.append(score)
    return scores


def calibrate_wape_threshold(records: list[dict]) -> float | None:
    """학습에 쓰지 않은 기간의 14일 WAPE 분포로 감지 기준을 정한다."""
    scores = sorted(rolling_wape(records))
    if not scores:
        return None
    position = (len(scores) - 1) * THRESHOLD_PERCENTILE / 100
    low = math.floor(position)
    high = math.ceil(position)
    value = scores[low] + (scores[high] - scores[low]) * (position - low)
    return max(1e-6, value)


def drift_rule(metadata: dict | None) -> dict:
    """모델의 감지 기준. WAPE 기준이 없는 기존 모델은 RMSE 기준을 계속 쓴다."""
    metadata = metadata or {}
    wape = metadata.get("drift_threshold_wape_pct")
    if wape is not None:
        return {"threshold": wape, "metric": "wape"}
    return {"threshold": metadata.get("drift_threshold_mwh"), "metric": "rmse"}


def compute_rmse(records: list[dict]) -> float:
    return (
        math.sqrt(
            sum((r["predicted"] - r["actual"]) ** 2 for r in records) / len(records)
        )
        if records
        else 0.0
    )


def assess_drift(
    records: list[dict], threshold: float | None, metric: str = "rmse"
) -> dict:
    unique = {
        r["timestamp"]: r
        for r in records
        if r.get("actual") is not None
        and math.isfinite(r["actual"])
        and math.isfinite(r["predicted"])
    }
    recent = sorted(unique.values(), key=lambda r: r["timestamp"])
    if recent:
        cutoff = parse_timestamp(recent[-1]["timestamp"]) - timedelta(days=WINDOW_SIZE)
        recent = [r for r in recent if parse_timestamp(r["timestamp"]) > cutoff]
    ready = len(recent) >= WINDOW_SIZE
    result = {
        "count": len(recent),
        "rmse": compute_rmse(recent) if recent else None,
        "wape_pct": wape_pct(
            [r["actual"] for r in recent], [r["predicted"] for r in recent]
        ),
        "threshold": threshold,
        "metric": metric,
        "ready": ready,
        "unit": "MWh",
    }
    if threshold is None or not math.isfinite(threshold) or threshold <= 0:
        return {**result, "ready": False, "status": "threshold_unavailable"}
    if not ready:
        return {**result, "status": "insufficient_data"}
    if metric == "wape":
        # 14일 실제 발전량이 모두 0이면 WAPE가 없다. 예측이 0이 아니면 저하로 본다.
        score = result["wape_pct"]
        degraded = result["rmse"] > 0 if score is None else score > threshold
    else:
        degraded = result["rmse"] > threshold
    return {**result, "status": "performance_degraded" if degraded else "ok"}
