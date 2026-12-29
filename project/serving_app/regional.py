"""제주 6개 지점 예보로 만든 지역 모델을 기본 모델로 쓸 때의 평가·재학습·내보내기.

예측식은 예비 모델과 같다(설비 이용률 × 설비용량 × 최근 발전 수준). 계산에는
metadata.json의 가중치를 쓰고, MLflow에는 이용률을 내는 같은 식의 Keras 모델을 등록한다.
"""

from datetime import timedelta

import numpy as np
from data.daily_features import parse_timestamp

from serving_app.fallback import FallbackModel, Sample

MODEL_TYPE = "regional"
MIN_TRAINING_SAMPLES = 30
HISTORY_DAYS = 14


def is_regional(metadata: dict | None) -> bool:
    return (metadata or {}).get("model_type") == MODEL_TYPE


def to_keras(model: FallbackModel):
    """입력(예보·계절) → 설비 이용률. 설비용량과 발전 수준은 곱하지 않은 값이다."""
    from tensorflow import keras

    scale = np.asarray(model.scale)
    kernel = np.asarray(model.weights[:-1]) / scale
    bias = model.weights[-1] - float(np.dot(kernel, np.asarray(model.center)))
    inputs = keras.layers.Input((len(kernel),))
    outputs = keras.layers.Dense(1, activation="relu", name="capacity_factor")(inputs)
    exported = keras.Model(inputs, outputs, name="solar_daily_regional")
    exported.compile(loss="mse")
    exported.get_layer("capacity_factor").set_weights(
        [kernel[:, None].astype("float32"), np.asarray([bias], dtype="float32")]
    )
    return exported


def check_export(keras_model, model: FallbackModel) -> None:
    """등록된 Keras 모델과 metadata 가중치가 같은 예측을 하는지 확인한다."""
    center, scale = np.asarray(model.center), np.asarray(model.scale)
    inputs = np.stack([center + step * scale for step in (-1, 0, 1)])
    expected = model.predict_many([Sample("", list(x), 1.0, 0) for x in inputs])
    actual = np.asarray(keras_model(inputs.astype("float32"), training=False))
    if actual.size != 3 or not np.allclose(actual.reshape(-1), expected, atol=1e-3):
        raise ValueError("지역 모델의 Keras 파일과 metadata 가중치가 다릅니다")


def with_baselines(data: list[Sample], rows: list[dict]) -> dict:
    """결측일을 건너뛴 최근 발전량으로 기준 예측을 만든다. 이력이 없는 날은 뺀다."""
    known = sorted(
        (parse_timestamp(r["timestamp"]), float(r["generation_mwh"]))
        for r in rows
        if r["generation_mwh"] is not None
    )
    result = {"samples": [], "persistence": [], "weekly_mean": []}
    for sample in data:
        target = parse_timestamp(sample.timestamp)
        oldest = target - timedelta(days=HISTORY_DAYS)
        recent = [value for day, value in known if oldest <= day < target]
        if recent:
            result["samples"].append(sample)
            result["persistence"].append(recent[-1])
            result["weekly_mean"].append(float(np.mean(recent[-7:])))
    result["timestamps"] = [s.timestamp for s in result["samples"]]
    result["y"] = [s.actual for s in result["samples"]]
    return result


def part(data: dict, keep) -> dict:
    indexes = [i for i, stamp in enumerate(data["timestamps"]) if keep(stamp)]
    return {key: [values[i] for i in indexes] for key, values in data.items()}
