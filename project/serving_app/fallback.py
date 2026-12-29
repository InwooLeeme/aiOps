"""14일 관측이 완전하지 않은 날을 위한 예비 모델. 결측을 채우지 않고 예보만 쓴다.

대상일 예보와 계절로 설비 이용률을 예측하고 마지막 설비용량과 최근 발전 수준을 곱한다.
선형 모델이라 가중치를 모델 번들의 metadata.json에 함께 저장한다.
"""

import math
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
from data import weather
from data.capacity import NO_SCOPE, CapacityScope
from data.daily_features import parse_timestamp

from serving_app.reference import GenerationLevel

# 2: 북부 한 지점 예보, 3: 제주 6개 지점 평균 예보. 계산식은 같다.
VERSION = 3
ALPHAS = (0.1, 1.0, 10.0, 50.0)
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


def _season(timestamp) -> tuple[float, float]:
    day = parse_timestamp(timestamp).timetuple().tm_yday
    phase = 2 * math.pi * (day - 1) / 365.25
    return math.sin(phase), math.cos(phase)


def features(timestamp, forecast: dict) -> list[float]:
    s, c = _season(timestamp)
    temperature, humidity, wind, cloud, radiation = (
        float(forecast[column]) for column in weather.FORECAST_COLUMNS
    )
    return [
        *(temperature, humidity, wind, cloud, radiation, s, c),
        *(radiation * s, radiation * c, radiation * cloud),
        *(cloud**2, radiation**2, radiation * temperature, humidity * radiation),
    ]


def _legacy_features(timestamp, capacity_mw: float, forecast: dict) -> list[float]:
    """버전 1 번들의 입력. 이미 등록된 모델을 불러올 때만 쓴다."""
    season = _season(timestamp)
    return [
        *weather.feature_vector(forecast, capacity_mw),
        *season,
        float(capacity_mw),
        *(value * capacity_mw for value in season),
    ]


@dataclass(frozen=True)
class Sample:
    timestamp: str
    inputs: list[float]
    scale: float  # 설비용량 × 24시간 × 최근 발전 수준
    actual: float


def forecast_for(timestamp, version: int = VERSION) -> dict | None:
    lookup = weather.lookup_region if version >= 3 else weather.lookup
    return lookup(timestamp)


def samples(
    rows: list[dict],
    reference,
    version: int = VERSION,
    scope: CapacityScope = NO_SCOPE,
    lookup=None,
) -> list[Sample]:
    """대상일의 설비용량과 관측은 쓰지 않고 그 전날까지의 값만 쓴다.

    lookup을 주면 저장된 학습용 예보 대신 그 예보를 쓴다.
    """
    levels = GenerationLevel(rows, reference, scope)
    result, capacity, known_at = [], None, None
    for row in sorted(rows, key=lambda r: r["timestamp"]):
        stamp = parse_timestamp(row["timestamp"])
        stamp_text = row["timestamp"]
        forecast = lookup(stamp_text) if lookup else forecast_for(stamp_text, version)
        fresh = known_at and (stamp - known_at).days <= MAX_CAPACITY_AGE_DAYS
        if fresh and forecast and row["generation_mwh"] is not None:
            result.append(
                Sample(
                    row["timestamp"],
                    features(row["timestamp"], forecast),
                    scope.apply(row["timestamp"], capacity)
                    * 24
                    * levels.factor(row["timestamp"]),
                    float(row["generation_mwh"]),
                )
            )
        if row["capacity_mw"] is not None:
            capacity, known_at = row["capacity_mw"], stamp
    return result


class FallbackModel:
    def __init__(
        self,
        center,
        scale,
        weights,
        reference=None,
        version=VERSION,
        scope: CapacityScope = NO_SCOPE,
    ):
        self.center, self.scale, self.weights = center, scale, weights
        self.reference, self.version, self.scope = reference, version, scope

    def _matrix(self, inputs) -> np.ndarray:
        scale = np.asarray(self.scale)
        scaled = (np.asarray(inputs, dtype=float) - np.asarray(self.center)) / scale
        return np.column_stack([scaled, np.ones(len(scaled))])

    def predict_many(self, data: list[Sample]) -> np.ndarray:
        factor = self._matrix([s.inputs for s in data]) @ np.asarray(self.weights)
        return np.maximum(0.0, factor) * np.asarray([s.scale for s in data])

    def predict(
        self, timestamp, capacity_mw: float, forecast: dict, level: float = 1.0
    ) -> float:
        if self.version == 1:
            inputs, scale = _legacy_features(timestamp, capacity_mw, forecast), 1.0
        else:
            inputs = features(timestamp, forecast)
            scale = self.scope.apply(timestamp, capacity_mw) * 24 * level
        value = float(self.predict_many([Sample(str(timestamp), inputs, scale, 0)])[0])
        if not math.isfinite(value):
            raise ValueError("예비 모델이 유한한 발전량을 반환하지 않았습니다")
        return value

    def forecast(self, timestamp) -> dict | None:
        """이 모델이 학습에 쓴 종류의 저장된 예보."""
        return forecast_for(timestamp, self.version)

    def level(self, rows: list[dict], timestamp) -> float:
        """최근 발전 수준 보정값. 보정이 없던 버전 1은 항상 1."""
        if self.version == 1 or not self.reference:
            return 1.0
        return GenerationLevel(rows, self.reference, self.scope).factor(timestamp)

    def rmse(self, data: list[Sample]) -> float:
        errors = self.predict_many(data) - np.asarray([s.actual for s in data])
        return float(np.sqrt(np.mean(errors**2)))

    def records(self, data: list[Sample]) -> list[dict]:
        return [
            {
                "timestamp": sample.timestamp,
                "actual": sample.actual,
                "predicted": float(value),
            }
            for sample, value in zip(data, self.predict_many(data), strict=True)
        ]

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "center": list(self.center),
            "scale": list(self.scale),
            "weights": list(self.weights),
            "reference": self.reference,
            "capacity_scope": self.scope.to_dict(),
        }

    @classmethod
    def from_metadata(cls, metadata: dict | None):
        """예비 모델이 없던 기존 번들이면 None."""
        saved = (metadata or {}).get("fallback")
        if not saved:
            return None
        if saved.get("version", 1) == 1:
            pairs = list(zip(saved["minimum"], saved["maximum"], strict=True))
            scale = [high - low if high > low else 1.0 for low, high in pairs]
            return cls(saved["minimum"], scale, saved["weights"], version=1)
        return cls(
            saved["center"],
            saved["scale"],
            saved["weights"],
            saved["reference"],
            saved["version"],
            CapacityScope.from_dict(saved.get("capacity_scope")),
        )


def fit(
    train: list[Sample],
    selection: list[Sample],
    reference,
    version: int = VERSION,
    scope: CapacityScope = NO_SCOPE,
) -> FallbackModel:
    """규제 강도는 선택 구간 RMSE로만 고른다."""
    if not train or not selection:
        raise ValueError("예비 모델의 학습·선택 자료가 필요합니다")
    inputs = np.asarray([s.inputs for s in train], dtype=float)
    center, spread = inputs.mean(axis=0), inputs.std(axis=0)
    scale = np.where(spread > 0, spread, 1.0)
    x = FallbackModel(center, scale, [])._matrix(inputs)
    y = np.asarray([s.actual / s.scale for s in train])
    candidates = []
    for alpha in ALPHAS:
        penalty = np.eye(x.shape[1]) * alpha
        penalty[-1, -1] = 0
        weights = np.linalg.solve(x.T @ x + penalty, x.T @ y)
        candidates.append(
            FallbackModel(
                center.tolist(),
                scale.tolist(),
                weights.tolist(),
                reference,
                version,
                scope,
            )
        )
    return min(candidates, key=lambda model: model.rmse(selection))
