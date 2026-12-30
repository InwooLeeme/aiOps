"""제주 일별 태양광 발전량 예측의 공용 설정."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "serving_app" / "models"
DATA_DIR = PROJECT_ROOT / "data"
LOG_DIR = PROJECT_ROOT / "logs"
RUNTIME_DIR = PROJECT_ROOT / "runtime"
DEFAULT_TRACKING_URI = f"sqlite:///{RUNTIME_DIR / 'mlflow.db'}"
ARTIFACT_DIR = RUNTIME_DIR / "mlartifacts"
LOG_MAX_BYTES = 5 * 1024 * 1024
SEED = 42
MODEL_NAME = "JejuSolarDailyPredictor"
# 시연 후보는 운영 레지스트리와 서빙 캐시에 섞이지 않도록 별도 이름에 등록한다.
DEMO_MODEL_NAME = "JejuSolarDailyPredictor-Demo"
BASE_EPOCHS = 20
FINE_TUNE_EPOCHS = 10
FINE_TUNE_LR = 1e-4
# 아래 세 값은 2022~2024년 자료로 골랐다(scripts/compare_retraining_rules.py).
# 승격하려면 기존 모델보다 RMSE가 이 비율 이상 낮아야 한다.
MIN_IMPROVEMENT = 0.10
# 교체한 모델이 최근 이만큼의 예측에서 이전 모델보다 이 비율 넘게 나쁘면 되돌린다.
ROLLBACK_WINDOW = 14
ROLLBACK_MARGIN = 0.05
# 게이트에서 탈락한 뒤 새 관측이 이만큼 쌓일 때까지 다시 학습하지 않는다.
RETRAIN_COOLDOWN_DAYS = 7
VALIDATION_SIZE = 14
# 결측이 있어도 재학습이 막히지 않도록 최근 45일 안의 정답 14건으로 검증한다.
VALIDATION_SPAN_DAYS = 45
# 예보 문제로 판단해도 이 횟수만큼 이어지면 모델도 다시 학습해 본다.
MAX_CONSECUTIVE_HOLDS = 7
