"""MLflow alias로 운영 모델을 지정한다. stage만 있는 기존 저장소도 읽을 수 있다."""

import time

from mlflow.exceptions import MlflowException

PRODUCTION_ALIAS = "production"
PROMOTED_TAG = "promoted_at"


def production_version(client, name: str):
    """운영 버전. alias가 없으면 예전 Production stage를 찾고, 둘 다 없으면 None."""
    try:
        return client.get_model_version_by_alias(name, PRODUCTION_ALIAS)
    except MlflowException as exc:
        # 저장소 종류에 따라 없는 alias를 서로 다른 코드로 알린다.
        if exc.error_code not in {"RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"}:
            raise
    versions = client.search_model_versions(f"name='{name}'", max_results=1000)
    return max(
        (v for v in versions if v.current_stage == "Production"),
        key=lambda v: int(v.version),
        default=None,
    )


def set_production(client, name: str, version: str) -> None:
    # 이력 표시용 태그가 먼저다. 마지막 alias 지정이 실제 교체이며 한 번에 바뀐다.
    client.set_model_version_tag(
        name, str(version), PROMOTED_TAG, str(int(time.time()))
    )
    client.set_registered_model_alias(name, PRODUCTION_ALIAS, str(version))


def stage_label(version, production) -> str:
    """화면 표시용 상태: 현재 운영 / 과거에 운영했던 버전 / 승격한 적 없음."""
    if production is not None and str(version.version) == str(production.version):
        return "Production"
    was_promoted = PROMOTED_TAG in (getattr(version, "tags", None) or {})
    if was_promoted or version.current_stage in {"Production", "Archived"}:
        return "Archived"
    return "None"
