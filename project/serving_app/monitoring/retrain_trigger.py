"""관측 배치 성능 저하 → 재학습 → 검증된 후보의 운영 모델 교체."""

import logging
import os
from datetime import timedelta

from data.daily_features import parse_timestamp, sample_windows

from serving_app import diagnosis
from serving_app.config import DEMO_MODEL_NAME, MODEL_NAME
from serving_app.monitoring.drift_detector import assess_drift

logger = logging.getLogger("solar_aiops")


def diagnose(records, rows, incumbent) -> dict | None:
    """진단에 실패해도 감지와 재학습은 계속한다."""
    try:
        return diagnosis.diagnose(records, rows, incumbent.metadata)
    except Exception:
        logger.exception("[진단] 실패: 원인 없이 재학습 여부를 판단합니다")
        return None


def should_retrain(cause: dict | None, force: bool = False) -> bool:
    return force or cause is None or cause["action"] == diagnosis.RETRAIN


def check_and_trigger(
    records: list[dict],
    threshold: float | None = None,
    *,
    metric="rmse",
    rows=None,
    incumbent=None,
    metadata_extra=None,
    demo=False,
    skip_reason=None,
    force_retrain=False,
) -> dict:
    """demo=True이면 재학습·검증까지만 하고 운영 모델은 교체하지 않는다."""
    result = assess_drift(records, threshold, metric)
    result["retraining"] = None
    if result["status"] != "performance_degraded":
        return result
    logger.warning(
        "[WARN] 태양광 예측 성능 저하%s: RMSE=%.3f MWh, WAPE=%s, 기준=%s %.3f%s",
        " (시연)" if demo else "",
        result["rmse"],
        "계산 불가" if result["wape_pct"] is None else f"{result['wape_pct']:.1f}%",
        metric.upper(),
        threshold,
        "%" if metric == "wape" else " MWh",
    )
    if rows is not None and incumbent is not None:
        result["diagnosis"] = diagnose(records, rows, incumbent)
    cause = result.get("diagnosis")
    if cause:
        logger.warning("[진단] %s: %s", cause["cause"], cause["message"])
    if skip_reason:
        result["retraining"] = {
            "status": "cooldown",
            "promoted": False,
            "reason": skip_reason,
        }
    elif not should_retrain(cause, force_retrain):
        result["retraining"] = {
            "status": "skipped",
            "promoted": False,
            "reason": cause["message"],
        }
    elif os.getenv("MODEL_SOURCE", "local").lower() != "mlflow":
        result["retraining"] = {
            "status": "blocked",
            "reason": "자동 재학습은 MODEL_SOURCE=mlflow에서 실행하세요",
        }
    elif rows is None or incumbent is None:
        result["retraining"] = {
            "status": "blocked",
            "reason": "평가에 사용한 데이터와 운영 모델이 필요합니다",
        }
    else:
        cutoff = max(r["timestamp"] for r in records)
        result["retraining"] = retrain_at(
            rows,
            cutoff,
            incumbent=incumbent,
            metadata_extra=metadata_extra,
            demo=demo,
        )
    return result


def retrain_at(
    rows: list[dict],
    cutoff: str,
    *,
    incumbent=None,
    metadata_extra=None,
    demo=False,
) -> dict:
    from serving_app import model_loader
    from serving_app.train_and_register import fine_tune

    if os.getenv("MODEL_SOURCE", "local").lower() != "mlflow":
        return {
            "status": "blocked",
            "reason": "재학습은 MODEL_SOURCE=mlflow에서 실행하세요",
        }
    stamp = parse_timestamp(cutoff)
    start = stamp - timedelta(days=365) + timedelta(days=1)
    history = [r for r in rows if start <= parse_timestamp(r["timestamp"]) <= stamp]
    incumbent = incumbent if incumbent is not None else model_loader.get_model()
    logger.info("[INFO] 자동 재학습 시작: 관측 종료=%s, 최근 365일", cutoff)
    try:
        result = fine_tune(
            history,
            incumbent=incumbent,
            model_name=DEMO_MODEL_NAME if demo else MODEL_NAME,
            promote=False,
            metadata_extra=metadata_extra,
        )
    except ValueError as exc:
        logger.warning("재학습 차단: %s", exc)
        return {"status": "blocked", "reason": str(exc), "promoted": False}
    except Exception as exc:
        logger.exception("재학습 실패: 기존 운영 모델 유지")
        return {"status": "failed", "reason": str(exc), "promoted": False}
    result["cutoff_timestamp"] = cutoff
    if not result.get("gate_passed"):
        logger.info("[INFO] 검증 게이트 미통과: 기존 운영 모델 유지")
        return {**result, "status": "gate_rejected"}
    try:
        # 결측된 target 기상값 대신 마지막 유효 평가 입력으로 로딩·추론 검증.
        window, _ = list(sample_windows(history, columns=incumbent.required_columns))[
            -1
        ]
        if demo:
            model_loader.verify_demo_candidate(result["version"], incumbent, window)
            logger.info(
                "[OK] 시연 후보 검증 통과: 시연 v%s, 운영 모델은 교체하지 않음",
                result["version"],
            )
            return {
                **result,
                "status": "demo_verified",
                "promoted": False,
                "demo_model_name": DEMO_MODEL_NAME,
                "demo_model_version": result["version"],
            }
        loaded = model_loader.promote_candidate(result["version"], incumbent, window)
    except Exception as exc:
        logger.exception("후보 활성화 실패: 기존 서빙 모델 유지")
        return {
            **result,
            "status": "activation_failed",
            "reason": str(exc),
            "promoted": False,
        }
    logger.info(
        "[OK] 검증 통과 → Production 승격 및 서빙 교체 완료: v%s",
        loaded.registry_version,
    )
    return {
        **result,
        "status": "promoted",
        "promoted": True,
        "served_model_version": loaded.registry_version,
    }
