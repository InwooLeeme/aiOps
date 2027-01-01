"""모델·스케일러·검증 메타데이터를 동일 학습 버전으로 함께 불러옵니다."""

import hashlib
import json
import logging
import math
import os
from pathlib import Path
from threading import RLock

from data import weather
from data.daily_features import (
    ALL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_COLUMNS,
    SEQ_LEN,
    SolarScaler,
)

from serving_app import reference, regional, registry
from serving_app.config import DEMO_MODEL_NAME, MODEL_DIR, MODEL_NAME
from serving_app.fallback import FallbackModel

LOCAL_BUNDLE_DIR = MODEL_DIR / "solar-daily"
_model_cache = None
_cache_lock = RLock()
_previous_cache = {}


def artifact_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_bundle(directory: Path):
    paths = {
        name: directory / name
        for name in ("model.keras", "scaler.json", "metadata.json")
    }
    if any(not path.is_file() for path in paths.values()):
        raise FileNotFoundError(
            "제주 태양광 모델 번들이 없습니다. "
            "python project/scripts/train_baseline_v1.py --csv <제주 CSV>를 실행하세요"
        )
    metadata = json.loads(paths["metadata.json"].read_text(encoding="utf-8"))
    if (
        metadata.get("feature_columns") not in (FEATURE_COLUMNS, ALL_FEATURES)
        or metadata.get("seq_len") != SEQ_LEN
    ):
        raise ValueError("모델의 feature_columns/seq_len이 현재 태양광 입력과 다릅니다")
    if (
        metadata.get("granularity") != "daily"
        or metadata.get("target") != "next_day_generation_mwh"
    ):
        raise ValueError("일별 총발전량 모델 번들이 필요합니다")
    if metadata.get("unit") != "MWh":
        raise ValueError("모델 발전량 단위가 MWh가 아닙니다")
    for name in ("model.keras", "scaler.json"):
        if metadata.get("artifact_sha256", {}).get(name) != artifact_hash(paths[name]):
            raise ValueError(f"모델 artifact 버전이 일치하지 않습니다: {name}")
    scaler = SolarScaler.load(paths["scaler.json"])
    if scaler.features != metadata["feature_columns"]:
        raise ValueError("모델과 스케일러의 입력 특징이 다릅니다")
    return scaler, metadata


class LoadedModel:
    def __init__(
        self,
        keras_model,
        scaler: SolarScaler,
        version: str,
        registry_version: str | None = None,
        metadata: dict | None = None,
    ):
        self._keras_model = keras_model
        self.scaler = scaler
        self.version = version
        self.registry_version = registry_version
        self.metadata = metadata or {}
        self.regional = None
        if regional.is_regional(self.metadata):
            self.regional = FallbackModel.from_metadata(self.metadata)
            if self.regional is None:
                raise ValueError("지역 모델의 가중치가 metadata에 없습니다")

    @property
    def uses_forecast(self) -> bool:
        return self.regional is not None or self.scaler.uses_forecast

    @property
    def required_columns(self) -> list[str]:
        """예측에 필요한 관측. 14일 관측 모델은 모든 변수를 입력으로 쓴다."""
        if self.regional:
            return reference.required_columns(self.regional.reference)
        return NUMERIC_COLUMNS

    def lookup_forecast(self, timestamp) -> dict | None:
        """이 모델이 쓰는 지점의 저장된 예보."""
        if self.regional:
            return self.regional.forecast(timestamp)
        return weather.lookup(timestamp)

    def ensure_forecast(self, timestamp) -> dict | None:
        if self.regional and self.regional.version >= 3:
            return weather.ensure_region(timestamp)
        return weather.ensure(timestamp)

    def predict_one(self, sequence: list[dict], forecast: dict | None = None) -> float:
        """forecast를 생략하면 저장된 대상일 예보를 찾아 쓴다."""
        import numpy as np

        if len(sequence) != SEQ_LEN:
            raise ValueError(f"정확히 {SEQ_LEN}일의 입력이 필요합니다")
        day = weather.next_day(sequence[-1]["timestamp"])
        if self.uses_forecast and forecast is None:
            forecast = self.lookup_forecast(day)
            if forecast is None:
                raise ValueError(
                    f"{day} 기상예보가 없습니다. target_forecast를 함께 보내거나 "
                    "scripts/fetch_weather_forecast.py로 예보를 받으세요"
                )
        if self.regional:
            return self.regional.predict(
                day,
                sequence[-1]["capacity_mw"],
                forecast,
                self.regional.level(sequence, day),
            )
        x = np.asarray(
            [self.scaler.transform_window(sequence, forecast)], dtype="float32"
        )
        predicted = float(
            np.asarray(self._keras_model(x, training=False)).reshape(-1)[0]
        )
        value = float(self.scaler.inverse_target(predicted))
        if not math.isfinite(value):
            raise ValueError("모델이 유한한 발전량을 반환하지 않았습니다")
        return max(0.0, value)


def _checked(keras_model, *args, **kwargs) -> LoadedModel:
    loaded = LoadedModel(keras_model, *args, **kwargs)
    if loaded.regional:
        regional.check_export(keras_model, loaded.regional)
    return loaded


def _load_from_local() -> LoadedModel:
    from tensorflow import keras

    scaler, metadata = read_bundle(LOCAL_BUNDLE_DIR)
    model = keras.models.load_model(LOCAL_BUNDLE_DIR / "model.keras")
    return _checked(
        model,
        scaler,
        f"solar-local-{metadata['artifact_sha256']['model.keras'][:12]}",
        metadata=metadata,
    )


def _load_from_mlflow(model_name=MODEL_NAME, *, version=None) -> LoadedModel:
    import mlflow.tensorflow
    from mlflow.tracking import MlflowClient

    from serving_app.tracking import configure_tracking

    configure_tracking()
    client = MlflowClient()
    if version is None:
        production = registry.production_version(client, model_name)
        if production is None:
            raise FileNotFoundError(f"{model_name}의 Production 모델이 없습니다")
        version = str(production.version)
    version = str(version)
    pinned = client.get_model_version(model_name, version)
    directory = Path(client.download_artifacts(pinned.run_id, "bundle"))
    scaler, metadata = read_bundle(directory)
    model = mlflow.tensorflow.load_model(f"models:/{model_name}/{version}")
    return _checked(
        model, scaler, "production", registry_version=version, metadata=metadata
    )


def _load_verified_candidate(model_name, version, incumbent, sequence) -> LoadedModel:
    """후보 번들의 게이트·기준 모델·실제 추론을 확인한다. 상태는 바꾸지 않는다."""
    replacement = _load_from_mlflow(model_name, version=str(version))
    if not replacement.metadata.get("gate_passed"):
        raise ValueError("검증 게이트를 통과한 후보만 승격할 수 있습니다")
    if str(replacement.metadata.get("parent_version")) != str(
        incumbent.registry_version
    ):
        raise ValueError("후보의 기준 모델이 현재 운영 모델과 다릅니다")
    value = replacement.predict_one(sequence)
    if not math.isfinite(value):
        raise ValueError("후보 모델이 유한한 발전량을 반환하지 않았습니다")
    return replacement


def verify_demo_candidate(version, incumbent, sequence) -> LoadedModel:
    """시연 후보가 로딩·추론되는지만 확인하고 Production과 캐시는 그대로 둔다."""
    return _load_verified_candidate(DEMO_MODEL_NAME, version, incumbent, sequence)


def promote_candidate(version, incumbent, sequence) -> LoadedModel:
    """후보 번들 로딩·실제 추론을 완료한 뒤 Production과 캐시를 교체한다."""
    from mlflow.tracking import MlflowClient

    global _model_cache
    replacement = _load_verified_candidate(MODEL_NAME, version, incumbent, sequence)
    if replacement.metadata.get("simulation"):
        raise ValueError("시연 데이터로 학습한 후보는 운영 모델로 승격할 수 없습니다")
    with _cache_lock:
        if _model_cache is not incumbent:
            raise ValueError("재학습 중 서빙 모델이 변경되었습니다")
        client = MlflowClient()
        production = registry.production_version(client, MODEL_NAME)
        if production is None or str(production.version) != str(
            incumbent.registry_version
        ):
            raise ValueError("재학습 중 Production 모델이 변경되었습니다")
        registry.set_production(client, MODEL_NAME, str(version))
        _model_cache = replacement
    return replacement


def rollback(version, sequence) -> LoadedModel:
    """예전에 운영했던 버전을 로딩·추론해 본 뒤 Production과 캐시를 되돌린다."""
    from mlflow.tracking import MlflowClient

    from serving_app.tracking import configure_tracking

    global _model_cache
    configure_tracking()
    client = MlflowClient()
    version = str(version)
    current = registry.production_version(client, MODEL_NAME)
    known = {
        str(v.version): v
        for v in client.search_model_versions(f"name='{MODEL_NAME}'", max_results=1000)
    }
    if version not in known:
        raise ValueError(f"v{version} 모델이 없습니다")
    if registry.stage_label(known[version], current) != "Archived":
        raise ValueError("예전에 운영했던 버전으로만 되돌릴 수 있습니다")
    replacement = _load_from_mlflow(version=version)
    if replacement.metadata.get("simulation"):
        raise ValueError("시연 데이터로 학습한 모델로는 되돌릴 수 없습니다")
    replacement.predict_one(sequence)
    with _cache_lock:
        registry.set_production(client, MODEL_NAME, version)
        _model_cache = replacement
    return replacement


def previous_model(model) -> LoadedModel | None:
    """자동 재학습으로 교체하기 직전의 모델. 없거나 불러오지 못하면 None.

    비교에만 쓰므로 실패해도 예측을 멈추지 않는다.
    """
    parent = model.metadata.get("parent_version")
    if not parent or not model.registry_version or model.metadata.get("simulation"):
        return None
    parent = str(parent)
    if parent not in _previous_cache:
        try:
            loaded = _load_from_mlflow(version=parent)
        except Exception:
            logging.getLogger("solar_aiops").exception(
                "이전 모델 v%s를 불러오지 못해 비교를 건너뜁니다", parent
            )
            return None
        _previous_cache.clear()
        _previous_cache[parent] = loaded
    return _previous_cache[parent]


def _load_model() -> LoadedModel:
    source = os.getenv("MODEL_SOURCE", "local").lower()
    if source == "mlflow":
        return _load_from_mlflow()
    if source != "local":
        raise ValueError("MODEL_SOURCE는 local 또는 mlflow여야 합니다")
    return _load_from_local()


def reload_model() -> LoadedModel:
    global _model_cache
    with _cache_lock:
        replacement = _load_model()
        _model_cache = replacement
        return replacement


def load_eager() -> LoadedModel:
    return reload_model()


def get_model() -> LoadedModel:
    with _cache_lock:
        if _model_cache is None:
            return reload_model()
        return _model_cache
