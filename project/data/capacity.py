"""발전량 집계에 포함된 것으로 보이는 설비용량.

2024년 6월 1일부터 발전량은 약 23% 줄었지만 설비용량 자료는 그대로다. 제주 재생에너지
입찰제도 시행일과 같아 참여 설비가 발전량에서만 빠진 것으로 추정하며, 공식 확인은 없다.
원본 자료는 바꾸지 않고 모델 입력을 계산할 때만 보정한다.
"""

import os
from dataclasses import dataclass

SINCE = "2024-06-01"
# 2024년 6월 한 달의 발전 수준 ÷ 같은 해 1~5월의 발전 수준.
FACTOR = 0.777


@dataclass(frozen=True)
class CapacityScope:
    since: str
    factor: float

    def __post_init__(self):
        if not 0 < self.factor <= 1:
            raise ValueError("설비용량 보정값은 0보다 크고 1 이하여야 합니다")

    def apply(self, timestamp, capacity_mw: float) -> float:
        if str(timestamp)[:10] < self.since:
            return float(capacity_mw)
        return float(capacity_mw) * self.factor

    def to_dict(self) -> dict:
        return {"since": self.since, "factor": self.factor}

    @classmethod
    def from_dict(cls, saved: dict | None) -> "CapacityScope":
        """보정 없이 학습한 기존 모델은 계속 보정하지 않는다."""
        return cls(saved["since"], saved["factor"]) if saved else NO_SCOPE


NO_SCOPE = CapacityScope(SINCE, 1.0)


def configured() -> CapacityScope:
    """새로 학습할 모델의 보정값. CAPACITY_SCOPE_FACTOR=1이면 끈다."""
    return CapacityScope(SINCE, float(os.getenv("CAPACITY_SCOPE_FACTOR") or FACTOR))
