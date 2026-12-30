"""발행 시각을 보존한 예측 기록과 이후 CSV 관측값의 연결."""

import json
import logging
import math
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta

from data.daily_features import KST, parse_timestamp

from serving_app import alerts, config
from serving_app.monitoring.drift_detector import assess_drift, drift_rule

logger = logging.getLogger("solar_aiops")


def now_kst():
    return datetime.now(KST).replace(tzinfo=None)


def forecast_context(input_end, *, now=None):
    now = now or now_kst()
    end = parse_timestamp(input_end)
    target = end + timedelta(days=1)
    return {
        "input_end_timestamp": end.isoformat(),
        "target_timestamp": target.isoformat(),
        "forecast_context": "future_input"
        if target > now
        else "historical"
        if target + timedelta(hours=1) <= now
        else "current",
        "data_age_hours": max(0, (now - end).total_seconds() / 3600),
        "issued_at": now.replace(tzinfo=KST).isoformat(),
    }


def db_path(request):
    return getattr(
        request.app.state, "forecast_db_path", config.RUNTIME_DIR / "forecasts-daily.db"
    )


@contextmanager
def database(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS forecasts (
                prediction_id TEXT PRIMARY KEY, model_version TEXT NOT NULL,
                target_timestamp TEXT NOT NULL, input_end_timestamp TEXT NOT NULL,
                issued_at TEXT NOT NULL, predicted REAL NOT NULL,
                monitoring_eligible INTEGER NOT NULL, exclusion_reason TEXT,
                forecast_context TEXT NOT NULL, actual REAL,
                UNIQUE(model_version, target_timestamp))""")
            columns = {
                r["name"] for r in connection.execute("PRAGMA table_info(forecasts)")
            }
            if "kind" not in columns:
                try:
                    connection.execute(
                        "ALTER TABLE forecasts "
                        "ADD COLUMN kind TEXT NOT NULL DEFAULT 'main'"
                    )
                except sqlite3.OperationalError as exc:
                    # 동시에 연 다른 연결이 먼저 추가했을 수 있다.
                    if "duplicate column" not in str(exc):
                        raise
            connection.execute("""CREATE TABLE IF NOT EXISTS monitoring_resets (
                model_version TEXT PRIMARY KEY, since TEXT NOT NULL)""")
            connection.execute("""CREATE TABLE IF NOT EXISTS monitoring_runs (
                model_version TEXT NOT NULL, cutoff TEXT NOT NULL, result TEXT NOT NULL,
                PRIMARY KEY(model_version, cutoff))""")
            # 교체하지 않았다면 이전 모델이 냈을 예측. 자동 되돌리기에 쓴다.
            connection.execute("""CREATE TABLE IF NOT EXISTS previous_predictions (
                prediction_id TEXT PRIMARY KEY, model_version TEXT NOT NULL,
                predicted REAL NOT NULL)""")
            yield connection
    finally:
        connection.close()


def previous_prediction(model, predict):
    """(이전 모델 버전, 같은 입력의 예측). 비교에 실패해도 운영 예측은 계속한다."""
    from serving_app import model_loader

    previous = model_loader.previous_model(model)
    if previous is None:
        return None
    try:
        value = float(predict(previous))
    except Exception:
        logger.exception("[비교] 이전 모델 예측 실패")
        return None
    if not math.isfinite(value):
        return None
    return str(previous.registry_version), round(value, 5)


def save_prediction(path, context, predicted, model, *, kind="main", previous=None):
    identity = str(model.registry_version or model.version)
    boundaries = [
        parse_timestamp(value)
        for key in ("training_end", "validation_end", "selection_end")
        if (value := model.metadata.get(key))
    ]
    reason = None
    if context["forecast_context"] != "current":
        reason = "historical"
    elif not boundaries:
        reason = "unknown_training_boundary"
    elif parse_timestamp(context["target_timestamp"]) <= max(boundaries):
        reason = "training_overlap"
    elif model.metadata.get("simulation"):
        reason = "simulation_model"
    identifier = uuid.uuid4().hex
    with database(path) as db:
        db.execute(
            "INSERT OR IGNORE INTO forecasts (prediction_id, model_version, "
            "target_timestamp, input_end_timestamp, issued_at, predicted, "
            "monitoring_eligible, exclusion_reason, forecast_context, kind) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                identifier,
                identity,
                context["target_timestamp"],
                context["input_end_timestamp"],
                context["issued_at"],
                predicted,
                reason is None,
                reason,
                context["forecast_context"],
                kind,
            ),
        )
        record = dict(
            db.execute(
                "SELECT * FROM forecasts WHERE model_version=? AND target_timestamp=?",
                (identity, context["target_timestamp"]),
            ).fetchone()
        )
        # 이미 발행한 예측이면 그때 저장한 비교값을 유지한다.
        if previous and record["prediction_id"] == identifier:
            db.execute(
                "INSERT INTO previous_predictions VALUES (?, ?, ?)",
                (identifier, *previous),
            )
    return record


def reset_monitoring(path, version):
    """되돌린 모델을 예전 오차로 바로 다시 평가하지 않도록 지금부터 새로 센다."""
    with database(path) as db:
        db.execute(
            "INSERT OR REPLACE INTO monitoring_resets VALUES (?, ?)",
            (str(version), now_kst().replace(tzinfo=KST).isoformat()),
        )


def overdue_actuals(path, *, days, remind_after):
    """실제값이 늦는 예측 수와 가장 오래된 날짜. 알릴 날이 아니면 0건.

    끝내 오지 않는 관측 때문에 매일 알리지 않도록, 늦은 예측이 새로 생긴 날과
    그 remind_after일 뒤에만 센다.
    """
    limit = (now_kst() - timedelta(days=days + 1)).isoformat()
    today = now_kst().replace(hour=0, minute=0, second=0, microsecond=0)
    newly_late = [
        (today - timedelta(days=days + 1 + extra)).isoformat()
        for extra in (0, remind_after)
    ]
    with database(path) as db:
        row = db.execute(
            "SELECT COUNT(*), MIN(target_timestamp) FROM forecasts "
            "WHERE monitoring_eligible=1 AND actual IS NULL AND target_timestamp<?",
            (limit,),
        ).fetchone()
        due = db.execute(
            "SELECT 1 FROM forecasts WHERE monitoring_eligible=1 "
            "AND actual IS NULL AND target_timestamp IN (?, ?) LIMIT 1",
            newly_late,
        ).fetchone()
    return (row[0], row[1]) if due else (0, None)


def monitoring_records(db, version):
    return [
        dict(r)
        for r in db.execute(
            "SELECT target_timestamp AS timestamp, predicted, actual, model_version, "
            "kind FROM forecasts WHERE model_version=? AND monitoring_eligible=1 "
            "AND actual IS NOT NULL AND issued_at > COALESCE("
            "(SELECT since FROM monitoring_resets WHERE model_version=?), '') "
            "ORDER BY target_timestamp DESC LIMIT 14",
            (version, version),
        )
    ][::-1]


def comparison(db, model) -> dict | None:
    """교체한 모델과 이전 모델의 최근 오차. 이전 모델이 없으면 None."""
    previous = model.metadata.get("parent_version") if model else None
    if not previous or not model.registry_version:
        return None
    version = str(model.registry_version)
    rows = db.execute(
        "SELECT f.target_timestamp AS timestamp, f.actual, f.predicted, "
        "p.predicted AS previous FROM forecasts f "
        "JOIN previous_predictions p USING (prediction_id) "
        "WHERE f.model_version=? AND p.model_version=? AND f.monitoring_eligible=1 "
        "AND f.actual IS NOT NULL AND f.issued_at > COALESCE("
        "(SELECT since FROM monitoring_resets WHERE model_version=?), '') "
        "ORDER BY f.target_timestamp DESC LIMIT ?",
        (version, str(previous), version, config.ROLLBACK_WINDOW),
    ).fetchall()

    def rmse(name):
        errors = [(r[name] - r["actual"]) ** 2 for r in rows]
        return math.sqrt(sum(errors) / len(errors)) if errors else None

    current, before = rmse("predicted"), rmse("previous")
    ready = len(rows) >= config.ROLLBACK_WINDOW
    return {
        "previous_version": str(previous),
        "count": len(rows),
        "required": config.ROLLBACK_WINDOW,
        "rmse": current,
        "previous_rmse": before,
        "cutoff_timestamp": rows[0]["timestamp"] if rows else None,
        "worse": ready and current > before * (1 + config.ROLLBACK_MARGIN),
    }


def rollback_if_worse(path, model) -> dict | None:
    """교체한 모델이 이전 모델보다 나쁘면 되돌린다. 호출자가 공용 잠금을 보유한다."""
    from data.daily_features import load_rows, sample_windows
    from data.storage import SAMPLE_CSV

    from serving_app import model_loader

    if os.getenv("MODEL_SOURCE", "local").lower() != "mlflow":
        return None
    with database(path) as db:
        compared = comparison(db, model)
    if not compared or not compared["worse"]:
        return None
    version, previous = str(model.registry_version), compared["previous_version"]
    scores = (
        f"최근 {compared['count']}건 RMSE {compared['rmse']:.1f} MWh, "
        f"이전 모델이라면 {compared['previous_rmse']:.1f} MWh"
    )
    try:
        window, _ = next(sample_windows(load_rows(SAMPLE_CSV)))
        # 되돌린 뒤 중단돼도 예전 오차로 다시 평가하지 않도록 먼저 초기화한다.
        reset_monitoring(path, previous)
        model_loader.rollback(previous, window)
    except Exception:
        logger.exception("[되돌리기] 실패: v%s를 계속 사용합니다", version)
        alerts.notify(
            f"auto-rollback-failed:{version}",
            f"모델 v{version}이 이전 모델보다 나쁘지만({scores}) 되돌리지 못했습니다. "
            "서버 로그를 확인하세요",
        )
        return None  # 감지와 재학습은 계속하고 다음 관측에서 다시 시도한다.
    alerts.notify(
        f"auto-rollback:{version}:{compared['cutoff_timestamp']}",
        f"모델 v{version}을 v{previous}로 자동으로 되돌렸습니다({scores})",
    )
    return {
        "status": "rolled_back",
        "model_version": version,
        "served_model_version": previous,
        "comparison": compared,
    }


def summary(path, model):
    version = str(model.registry_version or model.version) if model else None
    with database(path) as db:
        records = [
            dict(r)
            for r in db.execute(
                "SELECT * FROM forecasts ORDER BY issued_at DESC, rowid DESC LIMIT 30"
            )
        ]
        monitored = monitoring_records(db, version)
        rule = drift_rule(model.metadata if model else None, monitored)
        last = db.execute(
            "SELECT result FROM monitoring_runs ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        compared = comparison(db, model)
        pending = db.execute(
            "SELECT COUNT(*) FROM forecasts WHERE model_version=? "
            "AND monitoring_eligible=1 AND actual IS NULL",
            (version,),
        ).fetchone()[0]
    for record in records:
        record["monitoring_eligible"] = bool(record["monitoring_eligible"])
        record["absolute_error_mwh"] = (
            abs(record["predicted"] - record["actual"])
            if record["actual"] is not None
            else None
        )
    return {
        "records": records,
        "monitoring": assess_drift(monitored, **rule),
        "model_version": version,
        "pending_count": pending,
        "comparison": compared,
        "last_evaluation": json.loads(last[0]) if last else None,
    }


def cooldown_reason(db, version, cutoff):
    """같은 모델의 후보가 최근 게이트에서 탈락했다면 쉬어야 하는 이유."""
    since = parse_timestamp(cutoff) - timedelta(days=config.RETRAIN_COOLDOWN_DAYS)
    for row in db.execute(
        "SELECT cutoff, result FROM monitoring_runs WHERE model_version=? "
        "AND cutoff>? AND cutoff<? ORDER BY cutoff DESC",
        (version, since.isoformat(), cutoff),
    ):
        check = json.loads(row["result"]).get("check", {})
        if (check.get("retraining") or {}).get("status") == "gate_rejected":
            retry = parse_timestamp(row["cutoff"]) + timedelta(
                days=config.RETRAIN_COOLDOWN_DAYS
            )
            return (
                f"{row['cutoff'][:10]} 재학습 후보가 검증을 통과하지 못했습니다. "
                f"{retry.date()} 관측부터 다시 학습합니다"
            )
    return None


def evaluation_message(result) -> str | None:
    """성능 저하를 감지했을 때의 알림 문구. 정상이거나 대기 기간이면 None."""
    check = result["check"]
    trained = check.get("retraining") or {}
    if check["status"] != "performance_degraded" or trained.get("status") == "cooldown":
        return None
    outcome = {
        "promoted": f"새 모델 v{trained.get('served_model_version')}로 교체했습니다",
        "gate_rejected": "재학습 후보가 검증을 통과하지 못해 기존 모델을 유지합니다",
        "skipped": "재학습하지 않고 기존 모델을 유지합니다",
    }.get(
        trained.get("status"),
        f"재학습하지 못했습니다: {trained.get('reason') or '서버 로그를 확인하세요'}",
    )
    score = check.get("wape_pct")
    wape = "계산 불가" if score is None else f"{score:.1f}%"
    cause = (check.get("diagnosis") or {}).get("message")
    reason = f" 의심 원인: {cause}." if cause else ""
    return (
        f"{result['cutoff_timestamp'][:10]}까지 성능 저하 감지"
        f"(모델 v{result['model_version']}, WAPE {wape}).{reason} {outcome}"
    )


def held_long_enough(db, version, cutoff) -> bool:
    """재학습을 미룬 평가가 최근 연속으로 MAX_CONSECUTIVE_HOLDS번 이어졌는지."""
    rows = db.execute(
        "SELECT result FROM monitoring_runs WHERE model_version=? AND cutoff<? "
        "ORDER BY cutoff DESC LIMIT ?",
        (version, cutoff, config.MAX_CONSECUTIVE_HOLDS),
    ).fetchall()
    statuses = [
        (json.loads(row["result"]).get("check", {}).get("retraining") or {}).get(
            "status"
        )
        for row in rows
    ]
    return statuses == ["skipped"] * config.MAX_CONSECUTIVE_HOLDS


def _evaluate(path, records, rows, model, cutoff, rule, skip_reason, force):
    """예약한 평가를 실행하고 결과를 저장한다. 호출자가 공용 잠금을 보유한다."""
    from serving_app.monitoring.retrain_trigger import check_and_trigger

    version = str(model.registry_version or model.version)
    try:
        check = check_and_trigger(
            records,
            **rule,
            rows=rows,
            incumbent=model,
            skip_reason=skip_reason,
            force_retrain=force,
        )
    except Exception:
        logging.getLogger(__name__).exception("운영 관측 평가 실패")
        check = {
            **assess_drift(records, **rule),
            "retraining": {
                "status": "failed",
                "promoted": False,
                "reason": "평가 실패: 서버 로그 확인 후 다시 업로드하세요",
            },
        }
    result = {
        "model_version": version,
        "cutoff_timestamp": cutoff,
        "completed_at": now_kst().replace(tzinfo=KST).timestamp(),
        "check": check,
    }
    with database(path) as db:
        db.execute(
            "UPDATE monitoring_runs SET result=? WHERE model_version=? AND cutoff=?",
            (
                json.dumps(result, ensure_ascii=False, allow_nan=False),
                version,
                cutoff,
            ),
        )
    if message := evaluation_message(result):
        alerts.notify(f"evaluation:{version}:{cutoff}", message)
    return result


def reconcile(path, rows, *, background=False):
    """관측을 기존 예측에 연결하고 평가한다. 같은 모델·시각은 한 번만 평가한다.

    background=True이면 재학습이 필요할 때 별도 스레드에 맡기고 바로 반환한다.
    """
    from serving_app import model_loader
    from serving_app.monitoring.retrain_trigger import diagnose, should_retrain
    from serving_app.routers.predict import _replay_lock

    now = now_kst()
    matched = 0
    with database(path) as db:
        for row in rows:
            if (
                row.get("generation_mwh") is None
                or parse_timestamp(row["timestamp"]) + timedelta(days=1) > now
            ):
                continue
            matched += db.execute(
                "UPDATE forecasts SET actual=? "
                "WHERE target_timestamp=? AND actual IS NULL",
                (row["generation_mwh"], row["timestamp"]),
            ).rowcount
    if not _replay_lock.acquire(blocking=False):
        return {
            "matched": matched,
            "status": "busy",
            "message": "관측값은 저장했습니다. 작업 종료 후 다시 업로드하세요.",
        }
    handed_over = False
    try:
        model = model_loader._model_cache
        if model is None:
            return {"matched": matched, "status": "model_unavailable"}
        if undone := rollback_if_worse(path, model):
            return {"matched": matched, **undone}
        version = str(model.registry_version or model.version)
        with database(path) as db:
            db.execute("BEGIN IMMEDIATE")
            records = monitoring_records(db, version)
            rule = drift_rule(model.metadata, records)
            check = assess_drift(records, **rule)
            if not check["ready"]:
                return {"matched": matched, "status": "waiting", "monitoring": check}
            cutoff = records[-1]["timestamp"]
            actuals = {r["timestamp"]: r.get("generation_mwh") for r in rows}
            if any(actuals.get(r["timestamp"]) != r["actual"] for r in records):
                return {
                    "matched": matched,
                    "status": "observation_mismatch",
                    "message": "평가 구간 전체의 원래 관측값이 필요합니다.",
                }
            existing = db.execute(
                "SELECT result FROM monitoring_runs WHERE model_version=? AND cutoff=?",
                (version, cutoff),
            ).fetchone()
            epoch = now.replace(tzinfo=KST).timestamp()
            if existing:
                previous = json.loads(existing[0])
                training = previous.get("check", {}).get("retraining") or {}
                retryable = training.get("status") in {
                    "blocked",
                    "failed",
                    "activation_failed",
                }
                expired = previous.get("status") == "running" and (
                    epoch - previous.get("started_at", 0) >= 600
                )
                if not (retryable or expired):
                    return {"matched": matched, "status": "already_evaluated"}
            skip_reason = cooldown_reason(db, version, cutoff)
            force = held_long_enough(db, version, cutoff)
            db.execute(
                "INSERT OR REPLACE INTO monitoring_runs VALUES (?, ?, ?)",
                (
                    version,
                    cutoff,
                    json.dumps(
                        {
                            "status": "running",
                            "model_version": version,
                            "cutoff_timestamp": cutoff,
                            "started_at": epoch,
                        }
                    ),
                ),
            )
        job = (path, records, rows, model, cutoff, rule, skip_reason, force)
        will_train = (
            check["status"] == "performance_degraded"
            and skip_reason is None
            and os.getenv("MODEL_SOURCE", "local").lower() == "mlflow"
            and should_retrain(diagnose(records, rows, model), force)
        )
        if background and will_train:

            def train():
                try:
                    _evaluate(*job)
                except Exception:
                    logging.getLogger(__name__).exception("재학습 결과 저장 실패")
                finally:
                    _replay_lock.release()

            threading.Thread(target=train, name="solar-retraining").start()
            handed_over = True  # 이제 학습 스레드가 잠금을 해제한다.
            return {
                "matched": matched,
                "status": "training",
                "model_version": version,
                "cutoff_timestamp": cutoff,
                "monitoring": check,
            }
        return {"matched": matched, "status": "evaluated", **_evaluate(*job)}
    finally:
        if not handed_over:
            _replay_lock.release()
