"""매일 KST 0시대에 업로드된 최신 관측으로 운영 예측을 한 번 발행한다."""

import asyncio
import logging
import os
from datetime import timedelta
from pathlib import Path

from data import storage, weather
from data.daily_features import (
    SEQ_LEN,
    complete_point,
    load_rows,
    validate_sequence,
)

from serving_app import alerts, forecasts, model_loader
from serving_app.fallback import FallbackModel, latest_capacity

logger = logging.getLogger("solar_aiops")
POLL_SECONDS = 300
# 관측이 늦게 올라올 수 있으므로 0시 45분까지는 기본 모델을 쓸 수 있는지 기다린다.
FALLBACK_MINUTE = 45
ACTUALS_OVERDUE_DAYS = 3
OVERDUE_REMINDER_DAYS = 7
WAITING = {
    "waiting_for_data": "전날까지 완전한 14일 관측이 필요합니다",
    "waiting_for_weather": "오늘 기상예보를 받지 못했습니다",
}


def enabled() -> bool:
    return os.getenv("AUTO_FORECAST", "0") == "1"


def issue_forecast(path: Path) -> dict:
    """오늘 예측을 한 번 저장한다. 이미 있으면 유지한다.

    지역 모델은 전날 관측만 완전하면, 그 밖의 모델은 전날까지 14일이 모두 완전하면
    바로 발행한다. 아니면 0시 45분까지 기다렸다가 있는 자료로 예측한다(kind=fallback).
    """
    now = forecasts.now_kst()
    if now.hour != 0:
        return {"status": "outside_window"}
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    days = [(today - timedelta(days=i)).isoformat() for i in range(SEQ_LEN, 0, -1)]
    model = model_loader.get_model()
    identity = str(model.registry_version or model.version)
    with forecasts.database(path) as db:
        exists = db.execute(
            "SELECT 1 FROM forecasts WHERE model_version=? AND target_timestamp=?",
            (identity, today.isoformat()),
        ).fetchone()
    if exists:
        return {"status": "already_issued"}
    window = backup = capacity = None
    try:
        rows = load_rows(storage.latest_upload())
        by_day = {r["timestamp"]: r for r in rows}
        capacity = latest_capacity(rows, today)
        if model.regional is None:
            window = validate_sequence([by_day[day] for day in days])
        elif not complete_point(by_day[days[-1]], model.required_columns):
            raise ValueError("전날 관측이 완전하지 않습니다")
        elif capacity is None:
            raise ValueError("최근 설비용량이 없습니다")
    except (FileNotFoundError, KeyError, ValueError):
        # 결측은 채우지 않는다. 기다려도 오지 않으면 예보만 쓰는 예비 모델로 예측한다.
        backup = FallbackModel.from_metadata(model.metadata)
        if backup is None or capacity is None or now.minute < FALLBACK_MINUTE:
            return {"status": "waiting_for_data"}
    if backup or model.uses_forecast:
        ensure = model.ensure_forecast
        if backup:
            ensure = weather.ensure_region if backup.version >= 3 else weather.ensure
        try:
            if ensure(today) is None:
                return {"status": "waiting_for_weather"}
        except (OSError, ValueError, KeyError) as exc:
            # requests의 통신 오류는 OSError에 포함된다. 다음 확인 때 다시 받는다.
            logger.info("[자동 예측] 기상예보 받기 실패: %s", exc)
            return {"status": "waiting_for_weather"}

    def predict(source) -> float:
        direct = source.regional
        if backup:
            direct = FallbackModel.from_metadata(source.metadata)
        if not direct:
            return source.predict_one(window)
        level = direct.level(rows, today)
        return direct.predict(today, capacity, direct.forecast(today), level)

    value = predict(model)
    # 학습·추론 중 1시가 지났다면 save_prediction이 운영 집계에서 제외한다.
    context = forecasts.forecast_context(days[-1])
    kind = "fallback" if backup else "main"
    record = forecasts.save_prediction(
        path,
        context,
        round(value, 5),
        model,
        kind=kind,
        previous=forecasts.previous_prediction(model, predict),
    )
    logger.info(
        "[자동 예측] %s 예상 발전량 %.1f MWh, 모델 v%s%s",
        record["target_timestamp"][:10],
        record["predicted"],
        identity,
        " (관측 부족)" if backup else "",
    )
    if backup:
        alerts.notify(
            f"fallback:{today.date()}",
            f"{today.date()} 예측을 관측이 부족한 상태로 발행했습니다(예비 모델). "
            "최근 관측에 빠진 날이 있는지 확인하세요",
        )
    return {"status": "issued", "record": record}


def check_overdue(path: Path) -> None:
    count, oldest = forecasts.overdue_actuals(
        path, days=ACTUALS_OVERDUE_DAYS, remind_after=OVERDUE_REMINDER_DAYS
    )
    if count:
        alerts.notify(
            f"overdue:{forecasts.now_kst().date()}",
            f"예측 {count}건의 실제 발전량이 {ACTUALS_OVERDUE_DAYS}일 넘게 "
            f"올라오지 않았습니다(가장 오래된 날짜 {oldest[:10]}). CSV를 업로드하세요",
        )


def seconds_until_next_check(now) -> float:
    if now.hour == 0:
        return POLL_SECONDS
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    return (midnight + timedelta(days=1) - now).total_seconds() + 1


def poll(path: Path, waiting_for=None):
    """한 번 확인한다. 기다리는 중이면 (날짜, 이유)를 돌려준다."""
    now = forecasts.now_kst()
    try:
        status = issue_forecast(path)["status"]
        if status == "outside_window":
            if waiting_for and waiting_for[0] == now.date():
                alerts.notify(
                    f"missed:{now.date()}",
                    f"{now.date()} 예측을 발행하지 못했습니다: "
                    f"{WAITING[waiting_for[1]]}",
                )
            check_overdue(path)
        elif status not in WAITING:
            waiting_for = None
        elif waiting_for != (now.date(), status):
            waiting_for = (now.date(), status)
            logger.warning("[자동 예측] %s 예측 대기: %s", now.date(), WAITING[status])
    except Exception:
        logger.exception("[자동 예측] 실패: 다음 확인 때 다시 시도합니다")
        alerts.notify(
            f"error:{now.date()}",
            "자동 예측 중 오류가 발생했습니다. 서버 로그를 확인하세요",
        )
    return waiting_for


async def run(path: Path):
    waiting_for = None
    while True:
        waiting_for = await asyncio.to_thread(poll, path, waiting_for)
        await asyncio.sleep(seconds_until_next_check(forecasts.now_kst()))
