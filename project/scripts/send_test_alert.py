"""ALERT_WEBHOOK_URL로 시험 알림을 보내 설정을 확인합니다."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serving_app import alerts

if __name__ == "__main__":
    if not alerts.enabled():
        raise SystemExit("ALERT_WEBHOOK_URL을 먼저 설정하세요")
    if not alerts.send("시험 알림입니다"):
        raise SystemExit("알림을 보내지 못했습니다. 웹훅 주소를 확인하세요")
    print("시험 알림을 보냈습니다")
