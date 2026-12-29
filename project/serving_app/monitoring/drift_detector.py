"""최근 14건 예측 오차 감시. 성능 저하만으로 개념 드리프트를 단정하지 않는다."""

import math
from datetime import timedelta

from data.daily_features import parse_timestamp

from serving_app.evaluation import wape_pct

WINDOW_SIZE = 14
# 결측이 있어도 멈추지 않도록 최근 21일 안의 14건이면 평가한다.
MAX_SPAN_DAYS = 21
# 거짓 경보는 승격 게이트가 막지만 놓친 저하는 그대로 남으므로 상위 10%부터 감지한다.
THRESHOLD_PERCENTILE = 90


def rolling_wape(records: list[dict]) -> list[float]:
    """최근 21일 안의 14건으로 만든 모든 구간의 WAPE. 운영 판정과 같은 규칙이다."""
    by_day = {parse_timestamp(r["timestamp"]): r for r in records}
    days = sorted(by_day)
    scores = []
    for end in range(WINDOW_SIZE, len(days) + 1):
        window = days[end - WINDOW_SIZE : end]
        if (window[-1] - window[0]).days >= MAX_SPAN_DAYS:
            continue
        score = wape_pct(
            [by_day[day]["actual"] for day in window],
            [by_day[day]["predicted"] for day in window],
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


def drift_rule(metadata: dict | None, records: list[dict] = ()) -> dict:
    """모델의 감지 기준. WAPE 기준이 없는 기존 모델은 RMSE 기준을 계속 쓴다.

    예비 모델은 원래 오차가 더 크므로, 예비 예측이 섞인 만큼 기준도 섞어서 쓴다.
    """
    metadata = metadata or {}
    wape = metadata.get("drift_threshold_wape_pct")
    backup = (metadata.get("fallback") or {}).get("drift_threshold_wape_pct")
    if wape is not None and backup is not None and records:
        recent = sorted(records, key=lambda r: r["timestamp"])[-WINDOW_SIZE:]
        share = sum(r.get("kind") == "fallback" for r in recent) / len(recent)
        wape = wape * (1 - share) + backup * share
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
        cutoff = parse_timestamp(recent[-1]["timestamp"]) - timedelta(
            days=MAX_SPAN_DAYS
        )
        recent = [r for r in recent if parse_timestamp(r["timestamp"]) > cutoff]
        recent = recent[-WINDOW_SIZE:]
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
