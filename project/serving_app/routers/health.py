"""헬스체크 엔드포인트."""

from fastapi import APIRouter, Response

from serving_app import model_loader

router = APIRouter()


@router.get("/health")
def health():
    model_loaded = model_loader._model_cache is not None
    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "loading_mode": _current_loading_mode(),
    }


@router.get("/ready")
def ready(response: Response):
    """예측할 모델이 준비됐는지 확인한다. 준비 전이면 503을 반환한다."""
    loaded = model_loader._model_cache is not None
    response.status_code = 200 if loaded else 503
    return {"ready": loaded}


def _current_loading_mode() -> str:
    import os

    return os.getenv("LOADING_MODE", "lazy")
