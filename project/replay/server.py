"""재생용 서버 진입점. 실제 서비스 앱에서 시계와 외부 예보 API만 바꿔 끼운다.

서비스 코드는 이 파일을 모른다. 운영 서버에서는 실행하지 마세요.
"""

import json
import logging
import os
from datetime import date, datetime, timedelta
from pathlib import Path

import uvicorn
from data import weather
from serving_app import config, forecasts, scheduler
from serving_app.main import app

CONTROL = Path(os.environ["REPLAY_CONTROL"])
FORECASTS = weather.read_csv(Path(os.environ["REPLAY_FORECASTS"]))
EVENTS = Path(os.environ["REPLAY_EVENTS"])
_waiting = {"for": None}


class EventLog(logging.Handler):
    """서비스 로그를 가상 시각과 함께 남긴다. 알림도 "[알림]"으로 여기에 쌓인다."""

    def emit(self, record):
        line = {
            "now": control()["now"],
            "level": record.levelname,
            "message": record.getMessage(),
        }
        with EVENTS.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(line, ensure_ascii=False) + "\n")


def control() -> dict:
    return json.loads(CONTROL.read_text(encoding="utf-8"))


def replay_now() -> datetime:
    return datetime.fromisoformat(control()["now"])


def replay_fetch(start: str, end: str, url=None, points=None) -> dict[str, dict]:
    """Open-Meteo 대신 24시간 전에 발표된 예보를 준다. 미래 날짜는 주지 않는다."""
    if start != end or date.fromisoformat(start) > replay_now().date():
        raise ValueError("재생 중에는 오늘 예보만 받을 수 있습니다")
    if len(points or ()) != len(weather.REGION_POINTS):
        raise ValueError("재생에는 6개 지점 평균 예보만 준비돼 있습니다")
    mode = control()["forecast"]
    if mode == "down":
        raise OSError("재생: 예보 서버 장애")
    day = date.fromisoformat(start) - timedelta(days=control()["shift_days"])
    return {start: FORECASTS[day.isoformat()]}


@app.post("/replay/poll")
def poll():
    """운영에서 5분마다 도는 자동 예측 확인을 가상 시각에 한 번 실행한다."""
    path = config.RUNTIME_DIR / "forecasts-daily.db"
    _waiting["for"] = scheduler.poll(path, _waiting["for"])
    today = replay_now().replace(hour=0, minute=0, second=0, microsecond=0)
    with forecasts.database(path) as db:
        row = db.execute(
            "SELECT predicted, kind, model_version, monitoring_eligible FROM forecasts "
            "WHERE target_timestamp=? ORDER BY issued_at DESC, rowid DESC LIMIT 1",
            (today.isoformat(),),
        ).fetchone()
    return {"forecast": dict(row) if row else None}


def main():
    forecasts.now_kst = replay_now
    weather.fetch_daily = replay_fetch
    logging.getLogger("solar_aiops").addHandler(EventLog())
    # 정적 화면이 모든 경로를 받기 전에 재생용 경로가 먼저 걸리게 한다.
    app.router.routes.insert(0, app.router.routes.pop())
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ["REPLAY_PORT"]))


if __name__ == "__main__":
    main()
