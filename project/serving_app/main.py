"""제주 태양광 예측 API와 운영 대시보드 진입점."""

import asyncio
import logging
import os
from contextlib import asynccontextmanager, suppress
from logging.handlers import RotatingFileHandler

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from serving_app import config, model_loader, scheduler
from serving_app.auth import require_api_key
from serving_app.config import LOG_DIR, LOG_MAX_BYTES
from serving_app.request_metrics import record_prediction_request
from serving_app.routers import dashboard, data, health, logs, predict

# 태양광 운영 로그를 전용 파일에 남긴다.
# (routers/logs.py가 같은 디렉토리를 읽기 전용으로 노출한다.) 여기서 이 로거 하나만
# 직접 설정하므로, uvicorn 자체 로깅 설정과 충돌하지 않는다.
_LOG_DIR = str(LOG_DIR)
os.makedirs(_LOG_DIR, exist_ok=True)
_aiops_logger = logging.getLogger("solar_aiops")
_aiops_logger.setLevel(logging.INFO)
if not _aiops_logger.handlers:
    _handler = RotatingFileHandler(
        os.path.join(_LOG_DIR, "solar_aiops.log"),
        maxBytes=LOG_MAX_BYTES,
        backupCount=3,
        encoding="utf-8",
    )
    _handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    _aiops_logger.addHandler(_handler)
    _aiops_logger.addHandler(logging.StreamHandler())  # 터미널에서도 동일하게 확인 가능


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("AUTO_PREPARE", "0") == "1":
        from serving_app.bootstrap import prepare_service

        prepare_service()
    if os.getenv("LOADING_MODE", "lazy") == "eager":
        model_loader.load_eager()
    else:
        print("[lazy] 모델은 첫 /predict 요청이 들어올 때 로드됩니다.")
    if not os.getenv("API_KEY"):
        _aiops_logger.warning(
            "API_KEY가 없어 인증 없이 실행합니다. 외부에 공개하지 마세요"
        )
    task = None
    if scheduler.enabled():
        path = getattr(
            app.state, "forecast_db_path", config.RUNTIME_DIR / "forecasts-daily.db"
        )
        task = asyncio.create_task(scheduler.run(path))
    try:
        yield
    finally:
        if task:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


app = FastAPI(title="Jeju Solar Forecast & Model Operations", lifespan=lifespan)
app.middleware("http")(record_prediction_request)
# 나중에 등록한 미들웨어가 바깥쪽이다. 거부한 요청은 본문을 읽지 않고 지표에도 빠진다.
app.middleware("http")(require_api_key)

app.include_router(predict.router)
app.include_router(health.router)
app.include_router(data.router)  # 태양광 데이터 업로드
app.include_router(logs.router)  # 대시보드: 재학습 로그 파일 조회
app.include_router(dashboard.router)

_STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
app.mount(
    "/", StaticFiles(directory=_STATIC_DIR, html=True), name="static"
)  # 대시보드 UI
