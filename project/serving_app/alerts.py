"""운영 문제를 Slack 형식 웹훅으로 알린다. 주소가 없으면 로그만 남긴다."""

import logging
import os
import threading
import time

logger = logging.getLogger("solar_aiops")
REPEAT_SECONDS = 20 * 3600
_sent = {}
_lock = threading.Lock()


def enabled() -> bool:
    return bool(os.getenv("ALERT_WEBHOOK_URL"))


def send(message: str) -> bool:
    """전송 성공 여부. 알림 실패가 예측이나 재학습을 멈추게 하지 않는다."""
    import requests

    url = os.getenv("ALERT_WEBHOOK_URL")
    if not url:
        return False
    try:
        response = requests.post(
            url, json={"text": f"[제주 태양광 AIOps] {message}"}, timeout=10
        )
        response.raise_for_status()
        return True
    except requests.RequestException as exc:
        # 예외 문구에는 비밀인 웹훅 주소가 들어 있으므로 종류만 남긴다.
        logger.error("[알림] 전송 실패: %s", type(exc).__name__)
        return False


def notify(key: str, message: str) -> None:
    """같은 key는 하루에 한 번만 보낸다. 요청을 늦추지 않도록 별도 스레드를 쓴다."""
    now = time.time()
    with _lock:
        if now - _sent.get(key, 0) < REPEAT_SECONDS:
            return
        _sent[key] = now
    logger.warning("[알림] %s", message)
    if enabled():
        threading.Thread(target=send, args=(message,), daemon=True).start()
