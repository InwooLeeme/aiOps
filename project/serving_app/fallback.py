"""14일 관측이 완전하지 않은 날을 위한 예비 모델. 결측을 채우지 않고 예보만 쓴다.

입력은 대상일 예보, 마지막으로 알려진 설비용량, 계절이다. 선형 모델이라 가중치를
모델 번들의 metadata.json에 함께 저장한다.
"""

import math
from datetime import timedelta

import numpy as np
from data import weather
from data.daily_features import parse_timestamp

ALPHAS = (0.01, 0.1, 1.0, 10.0)
# 설비용량은 천천히 변하지만 너무 오래된 값은 쓰지 않는다.
MAX_CAPACITY_AGE_DAYS = 90


def latest_capacity(rows: list[dict], before) -> float | None:
    """대상일 전에 관측된 가장 최근 설비용량."""
    target = parse_timestamp(before)
    oldest = target - timedelta(days=MAX_CAPACITY_AGE_DAYS)
    for row in sorted(rows, key=lambda r: r["timestamp"], reverse=True):
        if row["capacity_mw"] is None:
            continue
        if oldest <= parse_timestamp(row["timestamp"]) < target:
            return row["capacity_mw"]
    return None


def features(timestamp, capacity_mw: float, forecast: dict) -> list[float]:
    day = parse_timestamp(timestamp).timetuple().tm_yday
    phase = 2 * math.pi * (day - 1) / 365.25
    season = [math.sin(phase), math.cos(phase)]
    return [
        *weather.feature_vector(forecast, capacity_mw),
        *season,
        float(capacity_mw),
        *(value * capacity_mw for value in season),
    ]


def samples(rows: list[dict]) -> list[tuple[str, list[float], float]]:
    """(날짜, 입력, 실제 발전량). 대상일의 설비용량 대신 그 전날까지의 값을 쓴다."""
    result, capacity, known_at = [], None, None
    for row in sorted(rows, key=lambda r: r["timestamp"]):
        stamp = parse_timestamp(row["timestamp"])
        forecast = weather.lookup(row["timestamp"])
        fresh = known_at and (stamp - known_at).days <= MAX_CAPACITY_AGE_DAYS
        if fresh and forecast and row["generation_mwh"] is not None:
            inputs = features(row["timestamp"], capacity, forecast)
            result.append((row["timestamp"], inputs, row["generation_mwh"]))
        if row["capacity_mw"] is not None:
            capacity, known_at = row["capacity_mw"], stamp
    return result


class FallbackModel:
    def __init__(self, minimum, maximum, weights):
        self.minimum, self.maximum, self.weights = minimum, maximum, weights

    def _matrix(self, inputs):
        low, high = np.asarray(self.minimum), np.asarray(self.maximum)
        span = np.where(high > low, high - low, 1.0)
        scaled = (np.asarray(inputs, dtype=float) - low) / span
        return np.column_stack([scaled, np.ones(len(scaled))])

    def predict_many(self, inputs) -> np.ndarray:
        return np.maximum(0.0, self._matrix(inputs) @ np.asarray(self.weights))

    def predict(self, timestamp, capacity_mw: float, forecast: dict) -> float:
        value = float(
            self.predict_many([features(timestamp, capacity_mw, forecast)])[0]
        )
        if not math.isfinite(value):
            raise ValueError("예비 모델이 유한한 발전량을 반환하지 않았습니다")
        return value

    def rmse(self, data) -> float:
        errors = self.predict_many([x for _, x, _ in data]) - [y for _, _, y in data]
        return float(np.sqrt(np.mean(errors**2)))

    def records(self, data) -> list[dict]:
        predicted = self.predict_many([x for _, x, _ in data])
        return [
            {"timestamp": stamp, "actual": float(actual), "predicted": float(value)}
            for (stamp, _, actual), value in zip(data, predicted, strict=True)
        ]

    def to_dict(self) -> dict:
        return {
            "minimum": list(self.minimum),
            "maximum": list(self.maximum),
            "weights": list(self.weights),
        }

    @classmethod
    def from_metadata(cls, metadata: dict | None):
        """예비 모델이 없던 기존 번들이면 None."""
        saved = (metadata or {}).get("fallback")
        if not saved:
            return None
        return cls(saved["minimum"], saved["maximum"], saved["weights"])


def fit(train, selection, *, scale_from: FallbackModel | None = None) -> FallbackModel:
    """규제 강도는 선택 구간 RMSE로만 고른다."""
    if not train or not selection:
        raise ValueError("예비 모델의 학습·선택 자료가 필요합니다")
    columns = list(zip(*(x for _, x, _ in train), strict=True))
    minimum = scale_from.minimum if scale_from else [min(c) for c in columns]
    maximum = scale_from.maximum if scale_from else [max(c) for c in columns]
    x = FallbackModel(minimum, maximum, [])._matrix([x for _, x, _ in train])
    y = np.asarray([y for _, _, y in train], dtype=float)
    candidates = []
    for alpha in ALPHAS:
        penalty = np.eye(x.shape[1]) * alpha
        penalty[-1, -1] = 0
        weights = np.linalg.solve(x.T @ x + penalty, x.T @ y)
        candidates.append(FallbackModel(minimum, maximum, weights.tolist()))
    return min(candidates, key=lambda model: model.rmse(selection))
