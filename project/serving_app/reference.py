"""관측 날씨로 계산한 기준 발전량과, 실제가 기준에서 벗어난 최근 발전 수준."""

import math
from datetime import timedelta

import numpy as np
from data.capacity import NO_SCOPE, CapacityScope
from data.daily_features import (
    CORE_COLUMNS,
    NUMERIC_COLUMNS,
    complete_point,
    parse_timestamp,
)

RIDGE = 0.01
LEVEL_DAYS = 14
LEVEL_SPAN_DAYS = 30
MIN_LEVEL_DAYS = 5
LEVEL_RANGE = (0.4, 1.6)
# 최근 변화가 계속된다고 단정하지 않고 절반(제곱근)만 반영한다. 2023년 자료로 골랐다.
LEVEL_STRENGTH = 0.5
# 풍속까지 쓰던 기존 모델의 가중치 수. 새로 학습하는 기준은 풍속을 쓰지 않는다.
WIND_WEIGHTS = 16


def uses_wind(weights) -> bool:
    return weights is not None and len(weights) == WIND_WEIGHTS


def required_columns(weights) -> list[str]:
    """이 가중치로 계산하는 데 필요한 관측."""
    return NUMERIC_COLUMNS if uses_wind(weights) else CORE_COLUMNS


def reference_features(
    row: dict, scope: CapacityScope = NO_SCOPE, wind: bool = False
) -> list[float]:
    """관측 날씨와 계절. 모두 설비용량에 비례하게 만든다."""
    day = parse_timestamp(row["timestamp"]).timetuple().tm_yday
    phase = 2 * math.pi * (day - 1) / 365.25
    s, c = math.sin(phase), math.cos(phase)
    cloud, humidity = row["cloud_cover"] / 10, row["humidity"] / 100
    values = [1, s, c, s * c, c * c - s * s]
    values += [cloud, cloud**2, cloud * s, cloud * c, cloud**2 * c]
    values += [humidity, humidity**2, humidity * c, humidity * cloud]
    values += [row["temperature"] / 30]
    if wind:
        values += [row["wind_speed"] / 10]
    capacity = scope.apply(row["timestamp"], row["capacity_mw"])
    return [capacity / 1000 * value for value in values]


def fit_weights(rows: list[dict], scope: CapacityScope = NO_SCOPE) -> list[float]:
    train = [r for r in rows if complete_point(r, CORE_COLUMNS)]
    if not train:
        raise ValueError("기준 발전량을 계산할 관측이 없습니다")
    x = np.asarray([reference_features(r, scope) for r in train], dtype=float)
    y = np.asarray([r["generation_mwh"] for r in train], dtype=float)
    return np.linalg.solve(x.T @ x + RIDGE * np.eye(x.shape[1]), x.T @ y).tolist()


def expected_generation(
    weights, rows: list[dict], scope: CapacityScope = NO_SCOPE
) -> np.ndarray:
    wind = uses_wind(weights)
    x = np.asarray([reference_features(r, scope, wind) for r in rows], dtype=float)
    return np.maximum(0.0, x @ np.asarray(weights))


class GenerationLevel:
    """대상일 전날까지의 관측만으로 예측에 곱할 보정값을 계산한다."""

    def __init__(self, rows: list[dict], weights, scope: CapacityScope = NO_SCOPE):
        complete = sorted(
            (r for r in rows if complete_point(r, required_columns(weights))),
            key=lambda r: r["timestamp"],
        )
        self.days = [parse_timestamp(r["timestamp"]) for r in complete]
        self.actual = [float(r["generation_mwh"]) for r in complete]
        self.expected = (
            expected_generation(weights, complete, scope).tolist() if complete else []
        )

    def factor(self, timestamp) -> float:
        target = parse_timestamp(timestamp)
        oldest = target - timedelta(days=LEVEL_SPAN_DAYS)
        recent = [i for i, day in enumerate(self.days) if oldest <= day < target]
        recent = recent[-LEVEL_DAYS:]
        total = math.fsum(self.expected[i] for i in recent)
        # 최근 관측이 부족하면 보정하지 않는다.
        if len(recent) < MIN_LEVEL_DAYS or total <= 0:
            return 1.0
        ratio = math.fsum(self.actual[i] for i in recent) / total
        low, high = LEVEL_RANGE
        return min(max(ratio, low), high) ** LEVEL_STRENGTH
