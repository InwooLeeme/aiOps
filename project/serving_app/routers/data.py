"""태양광 CSV 업로드·품질 통계·예측 입력 미리보기."""

import uuid
from pathlib import Path

from data import weather
from data.daily_features import (
    NUMERIC_COLUMNS,
    SEQ_LEN,
    dataset_summary,
    decode_csv,
    load_rows,
    parse_timestamp,
    validate_sequence,
)
from data.storage import SAMPLE_CSV, UPLOAD_DIR, latest_upload, prune_uploads
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from serving_app import forecasts, model_loader

router = APIRouter(prefix="/data")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


@router.post("/upload")
async def upload(request: Request, file: UploadFile = File(...)):
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "CSV는 20MB 이하여야 합니다")
    try:
        rows = await run_in_threadpool(decode_csv, raw)
        if len(rows) < SEQ_LEN + 1:
            raise ValueError(f"최소 {SEQ_LEN + 1}행이 필요합니다")
        if parse_timestamp(rows[-1]["timestamp"]) > forecasts.now_kst():
            raise ValueError(
                f"아직 오지 않은 날짜({rows[-1]['timestamp'][:10]})가 포함되어 있습니다"
            )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    directory = Path(UPLOAD_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"solar_{uuid.uuid4().hex}.csv"
    path.write_bytes(raw)
    prune_uploads(directory)
    feedback = await run_in_threadpool(
        forecasts.reconcile, forecasts.db_path(request), rows, background=True
    )
    return {
        "filename": path.name,
        **dataset_summary(rows, model_columns()),
        "feedback": feedback,
    }


def model_columns():
    """현재 모델이 필요로 하는 관측. 모델이 없으면 모든 변수를 요구한다."""
    return getattr(model_loader._model_cache, "required_columns", NUMERIC_COLUMNS)


def current_dataset():
    try:
        path = Path(latest_upload())
        return path, load_rows(path)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/status")
def status():
    try:
        path, rows = current_dataset()
    except HTTPException as exc:
        if exc.status_code == 404:
            return {"exists": False}
        raise
    return {"filename": path.name, **dataset_summary(rows, model_columns())}


@router.get("/preview")
def preview():
    path, rows = current_dataset()
    # 모델마다 쓰는 예보 지점이 달라 현재 모델의 예보를 예제로 준다.
    model = model_loader._model_cache
    lookup = getattr(model, "lookup_forecast", weather.lookup)
    example = None
    for end in range(len(rows), SEQ_LEN - 1, -1):
        try:
            window = validate_sequence(
                rows[end - SEQ_LEN : end], columns=model_columns()
            )
        except ValueError:
            continue
        forecast = lookup(weather.next_day(window[-1]["timestamp"]))
        if forecast:
            # 예보 모델로 바로 실행할 수 있도록 예보가 있는 최근 구간을 우선한다.
            example = {"sequence": window, "target_forecast": forecast}
            break
        example = example or {"sequence": window}
    return {
        "filename": path.name,
        "source": "sample" if path.resolve() == SAMPLE_CSV.resolve() else "upload",
        **dataset_summary(rows, model_columns()),
        "example": example,
        **(
            forecasts.forecast_context(example["sequence"][-1]["timestamp"])
            if example
            else {}
        ),
    }
