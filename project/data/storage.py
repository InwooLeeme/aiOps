"""원본 태양광 CSV 보관. 다른 도메인의 과거 업로드는 자동 선택하지 않는다."""

import re
from pathlib import Path

UPLOAD_DIR = str(Path(__file__).resolve().parent / "uploads")

# 서버가 이름을 붙인 업로드만 정리한다. 직접 넣어 둔 CSV는 지우지 않는다.
GENERATED_NAME = re.compile(r"solar_[0-9a-f]{32}\.csv")
KEEP_UPLOADS = 30

SAMPLE_CSV = Path(__file__).resolve().parent / "sample_jeju_solar.csv"


def latest_upload(upload_dir: str | None = None) -> str:
    files = list(Path(upload_dir or UPLOAD_DIR).glob("solar_*.csv"))
    if not files:
        if SAMPLE_CSV.is_file():
            return str(SAMPLE_CSV)
        raise FileNotFoundError("제주 태양광 CSV를 업로드하거나 샘플을 준비하세요")
    return str(max(files, key=lambda p: p.stat().st_mtime_ns))


def prune_uploads(upload_dir: str | Path, keep: int = KEEP_UPLOADS) -> None:
    """최근 업로드 keep개만 남긴다. 서비스는 가장 최근 파일만 읽는다."""
    files = [p for p in Path(upload_dir).iterdir() if GENERATED_NAME.fullmatch(p.name)]
    files.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
    for path in files[keep:]:
        path.unlink(missing_ok=True)
