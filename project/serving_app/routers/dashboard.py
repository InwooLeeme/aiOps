"""운영 화면에 필요한 요청 지표, 모델 이력, 설정과 최근 이벤트의 읽기 전용 API."""

import json
import math
import os
import re
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Literal

from data.daily_features import FEATURE_COLUMNS, SEQ_LEN, load_rows, sample_windows
from data.storage import SAMPLE_CSV
from fastapi import APIRouter, HTTPException, Request
from mlflow.tracking import MlflowClient
from sqlalchemy.engine import make_url

from serving_app import (
    alerts,
    config,
    forecasts,
    model_loader,
    regional,
    registry,
    scheduler,
)
from serving_app.monitoring.drift_detector import (
    WINDOW_SIZE,
    assess_drift,
    drift_rule,
)
from serving_app.request_metrics import log_path, summarize
from serving_app.routers.predict import _replay_lock, recent_predictions
from serving_app.schemas import RollbackRequest

router = APIRouter()


def model_metadata() -> dict:
    return getattr(model_loader._model_cache, "metadata", {}) or {}


def finite_metric(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


@router.get("/metrics/summary")
def metrics_summary(request: Request, window: Literal["5m", "1h", "6h", "24h"] = "5m"):
    result = summarize(log_path(request), window)
    result["drift"] = assess_drift(
        list(recent_predictions), **drift_rule(model_metadata())
    )
    return result


@router.get("/system/info")
def system_info():
    metadata = model_metadata()
    rule = drift_rule(metadata)
    return {
        "seq_len": SEQ_LEN,
        "n_features": len(metadata["fallback"]["weights"]) - 1
        if regional.is_regional(metadata)
        else len(metadata.get("feature_columns") or FEATURE_COLUMNS),
        "uses_forecast": "forecast_radiation"
        in (metadata.get("feature_columns") or []),
        "model_type": metadata.get("model_type") or "sequence",
        "unit": "MWh",
        "horizon_days": 1,
        "granularity": "daily",
        "rmse_gate": finite_metric(metadata.get("gate_baseline_rmse")),
        "window_size": WINDOW_SIZE,
        "drift_metric": rule["metric"],
        "drift_threshold": finite_metric(rule["threshold"]),
        "base_epochs": config.BASE_EPOCHS,
        "fine_tune_epochs": config.FINE_TUNE_EPOCHS,
        "fine_tune_lr": config.FINE_TUNE_LR,
        "api_key_required": bool(os.getenv("API_KEY")),
        "auto_forecast": scheduler.enabled(),
        "capacity_factor": (metadata.get("capacity_scope") or {}).get("factor", 1),
        "alerts_enabled": alerts.enabled(),
        "fallback_ready": bool(metadata.get("fallback")),
        "model_source": os.getenv("MODEL_SOURCE", "local"),
        "loading_mode": os.getenv("LOADING_MODE", "lazy"),
    }


def version_info(client: MlflowClient, version, production=None) -> dict:
    score, mode = None, None
    params, metrics, tags, metadata = {}, {}, {}, {}
    if version.run_id:
        run = client.get_run(version.run_id)
        metrics, params, tags = run.data.metrics, run.data.params, run.data.tags
        score = metrics.get("rmse")
        mode = params.get("mode")
        if not params.get("validation_start"):
            try:
                path = client.download_artifacts(version.run_id, "bundle/metadata.json")
                metadata = json.loads(Path(path).read_text(encoding="utf-8"))
            except Exception:
                # 오래된 등록 이력은 비교 정보를 임의로 추정하지 않는다.
                pass
    return {
        "version": str(version.version),
        "created_at": version.creation_timestamp / 1000,
        "stage": registry.stage_label(version, production),
        "mode": mode,
        "rmse": score if score is not None and math.isfinite(score) else None,
        "wape_pct": finite_metric(metrics.get("validation_model_wape_pct")),
        "wape_recorded": "validation_model_wape_pct" in metrics
        or tags.get("wape_evaluated") == "true",
        "validation_start": params.get("validation_start")
        or metadata.get("validation_start"),
        "validation_end": params.get("validation_end")
        or metadata.get("validation_end"),
        "parent_version": params.get("parent_version")
        or metadata.get("parent_version"),
        "incumbent_rmse": finite_metric(metrics.get("validation_incumbent_rmse")),
        "incumbent_wape_pct": finite_metric(
            metrics.get("validation_incumbent_wape_pct")
        ),
        "weekly_mean_rmse": finite_metric(metrics.get("validation_weekly_mean_rmse")),
        "persistence_rmse": finite_metric(metrics.get("validation_persistence_rmse")),
        "simulation": tags.get("simulation") == "true"
        or metadata.get("simulation") is True,
    }


@router.get("/models/overview")
def models_overview():
    cached = model_loader._model_cache
    source = os.getenv("MODEL_SOURCE", "local")
    registry_version = getattr(cached, "registry_version", None)
    result = {
        "model_name": config.MODEL_NAME,
        "source": source,
        "model_loaded": cached is not None,
        "served_model": None,
        "production": None,
        "versions": [],
        "reload_required": False,
        "message": None,
    }
    if cached is not None:
        result["served_model"] = {
            "version": registry_version or cached.version,
            "rmse": finite_metric(
                model_metadata().get("validation_metrics", {}).get("rmse")
            ),
            "mode": model_metadata().get("mode"),
            "wape_pct": finite_metric(
                model_metadata().get("validation_metrics", {}).get("wape_pct")
            ),
            "wape_recorded": "wape_pct"
            in model_metadata().get("validation_metrics", {}),
            "gate_passed": model_metadata().get("gate_passed"),
            "stage": "Local" if source == "local" else "Unknown",
            "created_at": None,
            "validation_start": model_metadata().get("validation_start"),
            "validation_end": model_metadata().get("validation_end"),
            "simulation": model_metadata().get("simulation") is True,
        }
    uri = os.getenv("MLFLOW_TRACKING_URI", config.DEFAULT_TRACKING_URI)
    try:
        database = make_url(uri).database if uri.startswith("sqlite:") else None
        if database and database != ":memory:" and not Path(database).is_file():
            result["message"] = (
                "MLflow 저장소가 없습니다. 태양광 모델 학습과 등록을 먼저 실행하세요."
            )
            return result
        client = MlflowClient(tracking_uri=uri)
        versions = client.search_model_versions(
            f"name='{config.MODEL_NAME}'",
            max_results=1000,
            order_by=["version_number DESC"],
        )
        production = (
            registry.production_version(client, config.MODEL_NAME) if versions else None
        )
        result["versions"] = [
            version_info(client, v, production) for v in versions[:30]
        ]
        if production:
            result["production"] = version_info(client, production, production)
            result["reload_required"] = bool(
                source == "mlflow"
                and registry_version
                and registry_version != str(production.version)
            )
        served = next((v for v in versions if str(v.version) == registry_version), None)
        if served:
            result["served_model"] = version_info(client, served, production)
        if not versions:
            result["message"] = (
                "등록된 태양광 모델이 없습니다. 모델 학습을 먼저 실행하세요."
            )
    except Exception:
        # 조회 실패가 모델 서빙이나 다른 화면을 중단하지 않도록 상태를 표시합니다.
        result["message"] = (
            "MLflow 정보를 읽지 못했습니다. 서버 로그와 저장소 연결을 확인하세요."
        )
        import logging

        logging.getLogger(__name__).exception("MLflow 대시보드 조회 실패")
    return result


@router.post("/models/rollback")
def rollback(req: RollbackRequest, request: Request):
    """예전에 운영했던 버전으로 되돌린다. 재학습이나 시연 중에는 실행하지 않는다."""
    if os.getenv("MODEL_SOURCE", "local").lower() != "mlflow":
        raise HTTPException(422, "되돌리기는 MODEL_SOURCE=mlflow에서 실행하세요")
    if not _replay_lock.acquire(blocking=False):
        raise HTTPException(409, "재학습 또는 시연이 진행 중입니다")
    try:
        # 업로드 자료 상태와 관계없이 확인할 수 있도록 기본 샘플로 추론해 본다.
        window, _ = next(sample_windows(load_rows(SAMPLE_CSV)))
        try:
            loaded = model_loader.rollback(req.version, window)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
        forecasts.reset_monitoring(forecasts.db_path(request), loaded.registry_version)
        recent_predictions.clear()
    finally:
        _replay_lock.release()
    alerts.notify(
        f"rollback:{loaded.registry_version}:{time.time()}",
        f"운영 모델을 v{loaded.registry_version}로 되돌렸습니다",
    )
    return {"served_model_version": loaded.registry_version}


@router.get("/events/recent")
def recent_events():
    path = config.LOG_DIR / "solar_aiops.log"
    if not path.is_file():
        return []
    pattern = re.compile(
        r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}) \[(\w+)\] (.*)$"
    )
    with path.open(encoding="utf-8") as stream:
        lines = deque(stream, maxlen=200)
    events = []
    for line in reversed(lines):
        match = pattern.match(line.rstrip())
        if match:
            stamp, level, message = match.groups()
            try:
                timestamp = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S,%f").timestamp()
            except ValueError:
                continue
            events.append(
                {
                    "timestamp": timestamp,
                    "level": level,
                    "message": message,
                }
            )
        if len(events) == 20:
            break
    return events
