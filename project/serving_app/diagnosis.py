"""성능 저하의 원인을 규칙으로 나눈다. 확정이 아니라 자료가 가리키는 의심 원인이다.

- 기준 발전량: 그날 '관측된' 날씨라면 나왔어야 할 발전량. 과거 기간으로 적합해 고정한다.
- 발전 수준: 실제 발전량이 기준 발전량에서 벗어난 정도 → 출력 제한·설비 문제 등
- 예보 차이: 예보로 계산한 발전량과 기준 발전량의 차이 → 예보가 빗나간 정도
정상 범위는 적합에 쓰지 않은 기간의 14건 구간 분포로 정한다.
"""

import numpy as np
from data.capacity import NO_SCOPE, CapacityScope
from data.daily_features import CORE_COLUMNS, complete_point, parse_timestamp

from serving_app.fallback import FallbackModel, latest_capacity
from serving_app.reference import expected_generation, fit_weights, required_columns

WINDOW = 14
MAX_SPAN_DAYS = 21
MIN_OBSERVED = 7
MAX_FALLBACK_SHARE = 0.5
CAPACITY_CHANGE = 0.05
RETRAIN, HOLD, CHECK_DATA = "retrain", "hold", "check_data"


def _measure(weights, fallback, days, rows, scope, lookup=None) -> dict | None:
    """days는 (관측 행, 실제 발전량). 발전 수준과 예보 차이를 %로 계산한다."""
    expected = expected_generation(weights, [row for row, _ in days], scope)
    total = float(expected.sum())
    if total <= 0:
        return None
    actual = np.asarray([value for _, value in days])
    planned = []
    for row, _ in days:
        capacity = latest_capacity(rows, row["timestamp"]) or row["capacity_mw"]
        forecast = (lookup or fallback.forecast)(row["timestamp"])
        planned.append(
            fallback.predict(row["timestamp"], capacity, forecast) if forecast else None
        )
    known = [i for i, value in enumerate(planned) if value is not None]
    gap = None
    if len(known) >= MIN_OBSERVED:
        difference = np.asarray([planned[i] for i in known]) - expected[known]
        gap = float(np.abs(difference).sum() / max(expected[known].sum(), 1e-9) * 100)
    return {
        "generation_level_pct": float((actual.sum() - total) / total * 100),
        "forecast_gap_pct": gap,
    }


def fit(
    rows: list[dict],
    fallback: FallbackModel,
    train_end: str,
    limit_end: str,
    scope: CapacityScope = NO_SCOPE,
    limit_start: str | None = None,
    lookup=None,
):
    """train_end 전으로 기준을, [limit_start, limit_end)로 정상 범위를 정한다."""
    usable = [r for r in rows if complete_point(r, CORE_COLUMNS)]
    train = [r for r in usable if r["timestamp"] < train_end]
    limit_start = limit_start or train_end
    normal = [r for r in usable if limit_start <= r["timestamp"] < limit_end]
    if not train or len(normal) < WINDOW:
        return None
    weights = fit_weights(train, scope)
    levels, gaps = [], []
    for end in range(WINDOW, len(normal) + 1):
        window = normal[end - WINDOW : end]
        first, last = (parse_timestamp(window[i]["timestamp"]) for i in (0, -1))
        if (last - first).days >= MAX_SPAN_DAYS:
            continue
        measured = _measure(
            weights,
            fallback,
            [(r, r["generation_mwh"]) for r in window],
            rows,
            scope,
            lookup,
        )
        if measured:
            levels.append(measured["generation_level_pct"])
            if measured["forecast_gap_pct"] is not None:
                gaps.append(measured["forecast_gap_pct"])
    if not levels or not gaps:
        return None
    return {
        "weights": weights,
        # 예비 모델은 재학습으로 바뀌므로 진단용 사본을 따로 둔다.
        "forecast_model": fallback.to_dict(),
        "capacity_scope": scope.to_dict(),
        "level_low_pct": float(np.percentile(levels, 5)),
        "level_high_pct": float(np.percentile(levels, 95)),
        "forecast_gap_limit_pct": float(np.percentile(gaps, 95)),
    }


def _capacity_change(rows, first, last) -> float | None:
    before, after = latest_capacity(rows, first), latest_capacity(rows, last)
    return None if not before or not after else (after - before) / before


def diagnose(records: list[dict], rows: list[dict], metadata: dict) -> dict | None:
    """기준 모델이 없는 예전 번들이면 None. 이때는 기존처럼 재학습한다."""
    reference = metadata.get("diagnosis")
    if not reference or not records:
        return None
    fallback = FallbackModel.from_metadata({"fallback": reference["forecast_model"]})
    by_day = {r["timestamp"]: r for r in rows}
    # 실제 발전량은 예측 기록에 연결된 값을 쓴다.
    weather = [
        c for c in required_columns(reference["weights"]) if c != "generation_mwh"
    ]
    days = [
        (by_day[r["timestamp"]], float(r["actual"]))
        for r in records
        if r["timestamp"] in by_day
        and all(by_day[r["timestamp"]].get(c) is not None for c in weather)
    ]
    share = sum(r.get("kind") == "fallback" for r in records) / len(records)
    bias = sum(r["predicted"] - r["actual"] for r in records)
    evidence = {
        "observed_days": len(days),
        "fallback_share": share,
        "prediction_bias_mwh": bias / len(records),
        "capacity_change": _capacity_change(
            rows, records[0]["timestamp"], records[-1]["timestamp"]
        ),
    }
    measured = None
    if len(days) >= MIN_OBSERVED:
        measured = _measure(
            reference["weights"],
            fallback,
            days,
            rows,
            CapacityScope.from_dict(reference.get("capacity_scope")),
        )
    if measured is None:
        return _result(
            "data_gap",
            CHECK_DATA,
            f"원인을 판단할 날씨 관측이 {len(days)}일뿐입니다. 빠진 관측을 확인하세요",
            evidence,
        )
    evidence.update(measured)
    level, gap = measured["generation_level_pct"], measured["forecast_gap_pct"]
    # 둘 다 정상 범위를 벗어나면 한계 대비 더 크게 벗어난 쪽을 원인으로 본다.
    gap_excess = (gap or 0) / reference["forecast_gap_limit_pct"]
    limit = reference["level_low_pct"] if level < 0 else reference["level_high_pct"]
    level_excess = level / limit if limit * level > 0 else 0
    forecast_first = gap_excess > max(1, level_excess)
    if level < reference["level_low_pct"] and bias > 0 and not forecast_first:
        return _result(
            "generation_shortfall",
            RETRAIN,
            f"관측 날씨에 비해 실제 발전량이 {-level:.0f}% 낮습니다. "
            "출력 제한이나 설비 문제가 의심되니 운영 기록을 확인하세요",
            evidence,
        )
    if level > reference["level_high_pct"] and bias < 0 and not forecast_first:
        return _result(
            "generation_surplus",
            RETRAIN,
            f"관측 날씨에 비해 실제 발전량이 {level:.0f}% 높습니다. "
            "설비 증설이나 발전량 집계 기준 변경을 확인하세요",
            evidence,
        )
    if gap is not None and gap > reference["forecast_gap_limit_pct"]:
        return _result(
            "forecast_error",
            HOLD,
            f"예보로 계산한 발전량이 실제 날씨 기준과 {gap:.0f}% 어긋났습니다. "
            "재학습으로 해결되지 않아 기다립니다",
            evidence,
        )
    # 지역 모델은 결측일에도 같은 모델이라 예비 예측 비율이 원인이 되지 않는다.
    if share > MAX_FALLBACK_SHARE and metadata.get("model_type") != "regional":
        return _result(
            "data_gap",
            CHECK_DATA,
            f"최근 예측의 {share:.0%}가 예비 모델입니다. 빠진 관측을 확인하세요",
            evidence,
        )
    change = evidence["capacity_change"]
    if change is not None and abs(change) > CAPACITY_CHANGE:
        return _result(
            "capacity_change",
            RETRAIN,
            f"평가 기간에 설비용량이 {change:+.0%} 변했습니다",
            evidence,
        )
    return _result(
        "model_drift",
        RETRAIN,
        "예보와 발전 수준은 정상 범위라 모델이 최근 패턴과 맞지 않는 것으로 보입니다",
        evidence,
    )


def _result(cause, action, message, evidence) -> dict:
    return {"cause": cause, "action": action, "message": message, "evidence": evidence}
