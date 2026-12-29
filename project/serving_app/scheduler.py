"""매일 KST 0시대에 업로드된 최신 관측으로 운영 예측을 한 번 발행한다."""

import asyncio
import logging
import os
from datetime import timedelta
from pathlib import Path

from data import storage, weather
from data.daily_features import SEQ_LEN, load_rows, validate_sequence

from serving_app import forecasts, model_loader

logger = logging.getLogger("solar_aiops")
POLL_SECONDS = 300
WAITING = {
    "waiting_for_data": "전날까지 완전한 14일 관측이 필요합니다",
    "waiting_for_weather": "오늘 기상예보를 받지 못했습니다",
}


def enabled() -> bool:
    return os.getenv("AUTO_FORECAST", "0") == "1"


def issue_forecast(path: Path) -> dict:
    """전날까지 14일 관측이 완전하면 오늘 예측을 저장한다. 이미 있으면 유지한다."""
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
    try:
        rows = {r["timestamp"]: r for r in load_rows(storage.latest_upload())}
        window = validate_sequence([rows[day] for day in days])
    except (FileNotFoundError, KeyError, ValueError):
        return {"status": "waiting_for_data"}
    if model.scaler.uses_forecast:
        try:
            if weather.ensure(today) is None:
                return {"status": "waiting_for_weather"}
        except (OSError, ValueError, KeyError) as exc:
            # requests의 통신 오류는 OSError에 포함된다. 다음 확인 때 다시 받는다.
            logger.info("[자동 예측] 기상예보 받기 실패: %s", exc)
            return {"status": "waiting_for_weather"}
    value = model.predict_one(window)
    # 학습·추론 중 1시가 지났다면 save_prediction이 운영 집계에서 제외한다.
    context = forecasts.forecast_context(window[-1]["timestamp"])
    record = forecasts.save_prediction(path, context, round(value, 5), model)
    logger.info(
        "[자동 예측] %s 예상 발전량 %.1f MWh, 모델 v%s",
        record["target_timestamp"][:10],
        record["predicted"],
        identity,
    )
    return {"status": "issued", "record": record}


def seconds_until_next_check(now) -> float:
    if now.hour == 0:
        return POLL_SECONDS
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    return (midnight + timedelta(days=1) - now).total_seconds() + 1


async def run(path: Path):
    waiting_for = None
    while True:
        now = forecasts.now_kst()
        try:
            status = (await asyncio.to_thread(issue_forecast, path))["status"]
            if status in WAITING and waiting_for != (now.date(), status):
                waiting_for = (now.date(), status)
                logger.warning(
                    "[자동 예측] %s 예측 대기: %s", now.date(), WAITING[status]
                )
        except Exception:
            logger.exception("[자동 예측] 실패: 다음 확인 때 다시 시도합니다")
        await asyncio.sleep(seconds_until_next_check(forecasts.now_kst()))
