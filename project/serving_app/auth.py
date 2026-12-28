"""API_KEY가 설정되면 상태를 바꾸는 요청과 로그 조회에 키를 요구한다."""

import os
import secrets

from fastapi import Request
from fastapi.responses import JSONResponse

HEADER = "X-API-Key"


def requires_key(request: Request) -> bool:
    # 새 쓰기 API가 추가돼도 자동으로 보호되도록 경로가 아닌 메서드로 판단한다.
    path = request.url.path
    return (
        request.method not in {"GET", "HEAD", "OPTIONS"}
        or path == "/logs"
        or path.startswith("/logs/")
    )


async def require_api_key(request: Request, call_next):
    expected = os.getenv("API_KEY", "")
    if expected and requires_key(request):
        given = request.headers.get(HEADER, "")
        if not secrets.compare_digest(given.encode(), expected.encode()):
            return JSONResponse(
                {"detail": "API 키가 필요합니다. System 탭에서 키를 입력하세요."},
                status_code=401,
            )
    return await call_next(request)
