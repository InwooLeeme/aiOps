"""재생에 넣는 장애. 결과를 보기 전에 날짜와 크기를 고정했다."""

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Incident:
    name: str
    kind: str
    start: date
    end: date  # 마지막 날 포함
    description: str

    def active(self, day: date) -> bool:
        return self.start <= day <= self.end


CAPACITY_FACTOR_LIMIT = 0.08
FORECAST_SHIFT_DAYS = 9

INCIDENTS = (
    Incident(
        "late_upload",
        "upload_missing",
        date(2025, 2, 10),
        date(2025, 2, 14),
        "5일 동안 발전량을 올리지 않고 15일에 한꺼번에 올림",
    ),
    Incident(
        "forecast_blip",
        "forecast_down_until_0030",
        date(2025, 3, 5),
        date(2025, 3, 5),
        "0시부터 30분 동안 예보 서버 장애",
    ),
    Incident(
        "forecast_outage",
        "forecast_down",
        date(2025, 3, 20),
        date(2025, 3, 21),
        "이틀 동안 예보 서버 장애",
    ),
    Incident(
        "bad_uploads",
        "bad_csv",
        date(2025, 4, 10),
        date(2025, 4, 12),
        "깨진 파일, 1,000배 단위 오류, 미래 날짜 파일을 먼저 올린 뒤 정상 파일을 올림",
    ),
    Incident(
        "curtailment",
        "curtailment",
        date(2025, 5, 1),
        date(2025, 6, 15),
        "일별 발전량이 이용률 8%를 넘지 못함(합성 출력 제한)",
    ),
    Incident(
        "crash_in_training",
        "crash",
        date(2025, 5, 1),
        date(2025, 6, 15),
        "출력 제한 중 첫 재학습이 시작되면 서버를 강제 종료하고 다시 시작",
    ),
    Incident(
        "wrong_forecast",
        "forecast_shift",
        date(2025, 8, 10),
        date(2025, 8, 31),
        "9일 전 날짜의 예보가 들어옴",
    ),
    Incident(
        "scattered_gaps",
        "row_missing",
        date(2025, 10, 5),
        date(2025, 10, 19),
        "10월 5·12·19일 관측이 끝까지 빠짐",
    ),
)


def active(day: date, kind: str, incidents) -> Incident | None:
    return next((i for i in incidents if i.kind == kind and i.active(day)), None)


def observed_row(row: dict, day: date, incidents) -> dict | None:
    """장애를 적용한 관측. 관측 자체가 없으면 None."""
    if active(day, "row_missing", incidents) and (day.day - 5) % 7 == 0:
        return None
    if active(day, "curtailment", incidents):
        limit = row["capacity_mw"] * 24 * CAPACITY_FACTOR_LIMIT
        return {**row, "generation_mwh": min(row["generation_mwh"], limit)}
    return row
