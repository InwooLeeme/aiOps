"""전날 제출하는 시간별 예측에서 제출 시각까지 나와 있던 예보만 고르는 규칙.

Open-Meteo의 previous_dayN은 그 시각의 N×24시간 전에 계산한 예보다. 계산을 시작한 뒤
공개되기까지 몇 시간이 걸리므로 그 지연까지 지나야 제출에 쓸 수 있다고 본다.
"""

from datetime import datetime, timedelta

# 재생에너지 발전량 예측제도의 전날 제출 시각(KST).
SUBMISSION_HOURS = (10, 17)
# 전 지구 기상 모델은 보통 4~6시간 뒤에 공개된다. 가장 늦은 쪽으로 잡는다.
PUBLICATION_DELAY_HOURS = 6
OFFSETS = (1, 2)


def submitted_at(target: datetime, hour: int) -> datetime:
    """대상 시각이 속한 날의 전날 제출 시각."""
    day = target.replace(hour=0, minute=0, second=0, microsecond=0)
    return day - timedelta(days=1) + timedelta(hours=hour)


def usable_offset(target: datetime, hour: int) -> int:
    """제출 시각에 이미 공개돼 있던 가장 최근 예보가 며칠 전 것인지."""
    limit = submitted_at(target, hour)
    for offset in OFFSETS:
        published = target - timedelta(days=offset, hours=-PUBLICATION_DELAY_HOURS)
        if published <= limit:
            return offset
    raise ValueError("제출 시각 전에 공개된 예보가 없습니다")
