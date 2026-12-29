"""성능 저하의 원인을 규칙으로 나눈다. 확정이 아니라 자료가 가리키는 의심 원인이다.

- 기준 발전량: 그날 '관측된' 날씨라면 나왔어야 할 발전량. 과거 기간으로 적합해 고정한다.
- 발전 수준: 실제 발전량이 기준 발전량에서 벗어난 정도 → 출력 제한·설비 문제 등
- 예보 차이: 예보로 계산한 발전량과 기준 발전량의 차이 → 예보가 빗나간 정도
정상 범위는 적합에 쓰지 않은 기간의 14건 구간 분포로 정한다.
"""

import math

import numpy as np
from data import weather
from data.daily_features import complete_point, parse_timestamp

from serving_app.fallback import FallbackModel, latest_capacity

WINDOW = 14
MAX_SPAN_DAYS = 21
MIN_OBSERVED = 7
MAX_FALLBACK_SHARE = 0.5
CAPACITY_CHANGE = 0.05
RIDGE = 0.01
WEATHER_COLUMNS = (
    "capacity_mw",
    "temperature",
    "humidity",
    "wind_speed",
    "cloud_cover",
)
RETRAIN, HOLD, CHECK_DATA = "retrain", "hold", "check_data"


def reference_features(row: dict) -> list[float]:
    """관측 날씨와 계절. 모두 설비용량에 비례하게 만든다."""
    day = parse_timestamp(row["timestamp"]).timetuple().tm_yday
    phase = 2 * math.pi * (day - 1) / 365.25
    s, c = math.sin(phase), math.cos(phase)
    cloud, humidity = row["cloud_cover"] / 10, row["humidity"] / 100
    values = [1, s, c, s * c, c * c - s * s]
    values += [cloud, cloud**2, cloud * s, cloud * c, cloud**2 * c]
    values += [humidity, humidity**2, humidity * c, humidity * cloud]
    values += [row["temperature"] / 30, row["wind_speed"] / 10]
    return [row["capacity_mw"] / 1000 * value for value in values]


def _reference(weights, rows) -> np.ndarray:
    x = np.asarray([reference_features(r) for r in rows], dtype=float)
    return np.maximum(0.0, x @ np.asarray(weights))


def _measure(weights, fallback, days: list[tuple[dict, float]], rows) -> dict | None:
    """days는 (관측 행, 실제 발전량). 발전 수준과 예보 차이를 %로 계산한다."""
    expected = _reference(weights, [row for row, _ in days])
    total = float(expected.sum())
    if total <= 0:
        return None
    actual = np.asarray([value for _, value in days])
    planned = []
    for row, _ in days:
        capacity = latest_capacity(rows, row["timestamp"]) or row["capacity_mw"]
        forecast = weather.lookup(row["timestamp"])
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


def fit(rows: list[dict], fallback: FallbackModel, train_end: str, limit_end: str):
    """train_end 전으로 기준을 적합하고 [train_end, limit_end)로 정상 범위를 정한다."""
    usable = [r for r in rows if complete_point(r)]
    train = [r for r in usable if r["timestamp"] < train_end]
    normal = [r for r in usable if train_end <= r["timestamp"] < limit_end]
    if not train or len(normal) < WINDOW:
        return None
    x = np.asarray([reference_features(r) for r in train], dtype=float)
    y = np.asarray([r["generation_mwh"] for r in train], dtype=float)
    weights = np.linalg.solve(x.T @ x + RIDGE * np.eye(x.shape[1]), x.T @ y).tolist()
    levels, gaps = [], []
    for end in range(WINDOW, len(normal) + 1):
        window = normal[end - WINDOW : end]
        first, last = (parse_timestamp(window[i]["timestamp"]) for i in (0, -1))
        if (last - first).days >= MAX_SPAN_DAYS:
            continue
        measured = _measure(
            weights, fallback, [(r, r["generation_mwh"]) for r in window], rows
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
    days = [
        (by_day[r["timestamp"]], float(r["actual"]))
        for r in records
        if r["timestamp"] in by_day
        and all(by_day[r["timestamp"]].get(c) is not None for c in WEATHER_COLUMNS)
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
        measured = _measure(reference["weights"], fallback, days, rows)
    if measured is None:
        return _result(
            "data_gap",
            CHECK_DATA,
            f"원인을 판단할 날씨 관측이 {len(days)}일뿐입니다. 빠진 관측을 확인하세요",
            evidence,
        )
    evidence.update(measured)
    level, gap = measured["generation_level_pct"], measured["forecast_gap_pct"]
    if level < reference["level_low_pct"] and bias > 0:
        return _result(
            "generation_shortfall",
            RETRAIN,
            f"관측 날씨에 비해 실제 발전량이 {-level:.0f}% 낮습니다. "
            "출력 제한이나 설비 문제가 의심되니 운영 기록을 확인하세요",
            evidence,
        )
    if level > reference["level_high_pct"] and bias < 0:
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
            f"발전 수준은 정상이고 예보가 실제 날씨와 {gap:.0f}% 어긋났습니다. "
            "재학습으로 해결되지 않아 기다립니다",
            evidence,
        )
    if share > MAX_FALLBACK_SHARE:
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
