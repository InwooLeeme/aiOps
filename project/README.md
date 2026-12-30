# 제주 일별 태양광 발전량 예측 · AIOps

저장소 루트에서 실행합니다. Dashboard의 API 지표, 운영 예측 기록,
성능 감시, 자동 재학습, MLflow 이력을 제공하며 **대상일 기상예보 + 최근 발전 이력 → 대상일 총발전량**을 예측합니다.
데이터 출처: [한국동서발전 제주지역 태양광 발전량 예측 학습용 데이터셋](https://www.data.go.kr/data/15143885/fileData.do).
개별 발전소나 다음 날의 시간별 발전 곡선을 예측하는 모델은 아닙니다.

## 데이터와 예측 계약

- `data/aggregated/jeju_solar_daily_2019_2024.csv`: 2019~2024년 2,192일.
  발전량이 완전한 날짜 2,146일, 모든 입력 변수가 완전한 날짜 2,098일.
- 관측 자료는 발전량 합계(MWh), 설비용량 평균(MW), 기온·습도·풍속·전운량 평균입니다.
- **지역 모델(현재 기본)** 은 제주 6개 지점 평균 예보와 계절로 설비 이용률을 예측하고, 마지막 설비용량과 최근 발전 수준을 곱합니다.
- 14일 관측 모델(이전 기본, Ridge·LSTM)은 연속 14일 관측 8개 특징과 북부 한 지점 예보 10개 특징을 씁니다.
- 시간별 원본 CSV(CP949/UTF-8)도 업로드할 수 있습니다. KST 날짜별로 자동 집계합니다.
  각 변수의 유효 관측이 24개일 때만 합계/평균을 사용합니다. 원본은 보존합니다.
- 일별 집계 CSV는 변수별 유효 시간 수를 검사합니다. `관측 발전량 부분합`은 정답으로 사용하지 않습니다.
  정규화 CSV는 `timestamp,region,generation_mwh,capacity_mw,temperature,humidity,wind_speed,cloud_cover,granularity`
  컬럼을 사용하며 `granularity=daily`를 명시합니다. 정규화 값은 완전한 일별 관측을 의미합니다.
- 날짜는 KST 00:00 라벨이며 해당 날짜 24시간의 값입니다. 누락일·결측값을 0이나 보간값으로 채우지 않습니다.
  결측일을 가로질러 14일 입력을 만들지 않습니다. 정답 날짜의 **관측** 기상은 입력하지 않고 예보만 사용합니다.
- 하루가 끝나기 전의 집계값은 `/predict` 입력이나 실제값 연결에 사용할 수 없습니다.
  직전 날짜의 관측이 확정된 **대상 날짜 KST 00:00~00:59** 발행분만 운영 예측으로 집계합니다.
  이 수집 유예 시간에는 이미 대상 날짜가 시작되었으므로 엄밀한 하루 전 예보는 아닙니다.
  이후 발행분은 점검용으로 분류합니다. 실제 수집 지연·시간 구간 라벨은 운영 연동 시 확인해야 합니다.

업로드한 CSV에 아직 오지 않은 날짜, `설비용량 × 24시간`을 넘는 발전량, 10,000MW를 넘는
설비용량이 있으면 422로 거부합니다. `/predict` 입력에도 같은 발전량·설비용량 한계를 적용합니다.

### 기상예보

- `data/weather/jeju_region_forecast_daily.csv`: 2019~2024년 제주 6개 지점(북부·서귀포·성산·한림·구좌·대정) 예보의 단순 평균. 지역 모델이 씁니다.
- `data/weather/jeju_region_day_ahead_2024.csv`: 같은 지점의 24시간 전에 발표된 2024년 예보. 학습에는 쓰지 않고 감지 기준을 정할 때만 씁니다.
- `data/weather/jeju_forecast_daily.csv`: 북부 한 지점(33.45N 126.55E) 예보. 14일 관측 모델이 씁니다. 팀원이 수집한 자료입니다.
- [Weather data by Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0). 무료 API는 비상업적 용도로만 사용하세요.
- 관측 기상과는 평균 기온이 약 3℃ 낮은 등 체계적인 차이가 있어 `forecast_` 컬럼으로 분리합니다.
- **과거 예보는 발표 직후의 값을 이어 붙인 자료라 실제 하루 전 예보보다 정확합니다.**
  따라서 성능은 24시간 전에 발표된 예보로 잰 값을 기준으로 말해야 합니다. 다음 명령으로 재현합니다.

```bash
uv run python project/scripts/evaluate_day_ahead.py
```

- 저장된 예보가 없는 날짜는 `/predict`에 `target_forecast`를 함께 보내거나 예보를 먼저 받습니다.
  새 예보는 `runtime/weather_forecast.csv`(한 지점)와 `runtime/weather_region_forecast.csv`(6개 지점 평균)에 쌓이며 이미 저장한 날짜는 바꾸지 않습니다.
  긴 기간은 90일씩 나눠 받고 받을 때마다 저장하며, 중단되면 같은 명령으로 이어 받습니다.

```bash
uv run python project/scripts/fetch_weather_forecast.py --start 2025-01-01 --end 2025-01-07
```

이전 방식의 모델도 계속 불러오고 되돌릴 수 있습니다. 지역 모델로 바꾸려면 [MLflow와 시연](#mlflow와-시연)의
학습·등록 명령을 실행한 뒤 서버를 재시작하세요.

### 업로드와 자동 예측

현재는 CSV 업로드 방식이며 실시간 수집기는 없습니다. `AUTO_FORECAST=1`이면 매일 KST 0시대에
5분마다 확인하여 그날의 예측을 한 번 발행합니다. 예보가 없으면 Open-Meteo에서 자동으로 받습니다(API 키 불필요, 인터넷 연결 필요).

- 지역 모델은 **전날 관측**만 완전하면 바로 발행합니다. 그 전에 빠진 날이 있어도 됩니다.
- 전날 관측이 없으면 0시 45분까지 기다렸다가 있는 자료로 발행하고 기록의 `kind`를 `fallback`으로 남깁니다.
- 14일 관측 모델은 14일이 모두 완전해야 하며, 아니면 함께 저장된 예비 모델(지역 모델과 같은 방식)로 발행합니다.
- 최근 90일 안의 설비용량이나 그날의 예보가 없으면 발행하지 않습니다. 결측은 채우지 않습니다.

Docker에서는 기본으로 켜져 있습니다.
과거 CSV로 실행하면 과거 날짜 점검으로 표시하며 운영 성능에 포함하지 않습니다.

## 설치와 학습

```bash
uv sync --locked
uv run python project/scripts/train_baseline_v1.py \
  --csv project/data/aggregated/jeju_solar_daily_2019_2024.csv --epochs 20
uv run uvicorn serving_app.main:app --app-dir project --port 8077
```

학습 데이터는 2019~2022년, 후보 선택·조기 종료는 2023년 1~6월,
최종 검증 게이트는 2023년 7~12월, 테스트 보고는 2024년으로 분리합니다.
결측 때문에 실제 유효 평가 기간과 건수는 줄어듭니다.

후보는 LSTM, Ridge(강도 `0.01 / 0.1 / 1 / 10`), 지역 모델입니다. 같은 날짜의 선택 기간 RMSE가 가장 낮은 것을 고르며
최종 검증·테스트 정답은 후보 선택에 사용하지 않습니다. 지역 모델의 가중치는 `metadata.json`에 있고, 같은 식의 Keras 모델을
MLflow에 등록하며 불러올 때 두 값이 같은지 확인합니다.
같은 날짜의 **전날 발전량 유지**와 **최근 7일 발전량 평균**보다 RMSE가 모두 낮아야 등록합니다.
MAE/RMSE/WAPE와 월별 지표를 기록하며 시간별 모델의 주간/야간 지표는 사용하지 않습니다.
WAPE는 `절대 오차 합 / 실제 발전량 합 × 100`으로 계산한 백분율입니다.
실제 합계가 0이면 `null`(계산 불가)이며, MLflow 숫자 지표에서는 생략합니다.
운영 WAPE는 RMSE와 동일한 최근 14일 관측 구간으로 계산하며 14일 미만은 잠정값입니다.
**성능 저하 감지는 WAPE, 후보 선택·승격은 RMSE**를 기준으로 합니다.
기존 모델의 WAPE는 소급 추정하지 않고 미기록으로 표시하며 새 학습부터 저장합니다.
로컬 번들은 게이트 미통과 시에도 실험용으로 저장되므로 `gate_passed`를 확인해야 합니다.

### 성능

학습 결과(2026-12-29) 선택 후보는 `regional`입니다.

| 2023년 RMSE (MWh, 같은 날짜) | 지역 모델 | Ridge | LSTM | 전날 유지 | 최근 7일 평균 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 전반(선택) | **219** | 282 | 477 | - | - |
| 후반(검증 112일) | **200** | 293 | - | 596 | 498 |

아래는 **24시간 전에 발표된 예보**로 잰 값이며 대표 성능으로는 2025년을 사용합니다.

| 하루 전 예보 | RMSE | WAPE |
| --- | ---: | ---: |
| **2025년 365일, 지역 모델** | **269.9 MWh** | **16.2%** |
| 2025년 365일, 이전 기본 모델 | 309.5 MWh | 18.8% |
| 2025년 365일, 최근 7일 평균 | 551.9 MWh | 34.2% |
| 2025년 365일, 전날 유지 | 610.9 MWh | 35.0% |
| 2024년 351일, 지역 모델 (참고) | 272.3 MWh | 17.5% |

2025년은 가중치 학습과 후보 선택에 쓰지 않았습니다. 다만 이전 모델과의 2025년 비교를 보고 지역 모델을 후보에 넣기로 했으므로
완전히 독립적인 평가는 아닙니다. 2024년은 감지 기준과 설비용량 보정값을 정하는 데 썼습니다.

2025년 자료(`data/aggregated/jeju_solar_daily_2025.csv`)는 [한국동서발전 제주 기상관측 및 태양광 발전 현황](https://www.data.go.kr/data/15126430/fileData.do)의
시간별 자료를 날짜별로 집계한 것입니다(중복 행 제거, 이용허락범위 제한 없음). 풍속이 없어 월평균으로 대신했습니다.

```bash
uv run python project/scripts/evaluate_2025.py
uv run python project/scripts/evaluate_day_ahead.py
```

이전 모델과 실험 과정은 [EXPERIMENTS.md](EXPERIMENTS.md)에 있습니다.

## 예측과 운영 기록

[대시보드](http://localhost:8077/)에서 CSV를 업로드하고 입력 예제를 불러옵니다.
`GET /data/preview`는 최근 완전한 14일 입력을 `example`으로 반환합니다.
`POST /predict`에 이 JSON을 보내면 다음 날짜 총발전량을 예측합니다.
`project/data/predict_example.json`에도 일별 입력 예제를 제공합니다.

응답에는 `predicted_generation_mwh`, `target_timestamp`, `input_end_timestamp`,
`issued_at`, `prediction_id`, `model_version`, `forecast_context`, `monitoring_eligible`이 포함됩니다.
날짜 순서·중복·누락·결측 오류는 422입니다.

`runtime/forecasts-daily.db`에 최초 예측을 보존합니다. 같은 모델·대상 날짜를 다시 요청해도
최초 예측을 반환합니다. CSV 업로드가 도착하면 해당 날짜 종료 후 실제값을 연결하며 한 번
연결된 값은 덮어쓰지 않습니다. `GET /predictions/recent`에서 최근 30건을 조회합니다.
학습·후보 선택·검증 범위와 겹치는 예측, 과거 점검, 합성 시연 모델의 예측은 운영 감시에서 제외합니다.

최근 21일 안에 현재 모델의 실제값이 14건 연결되면 성능을 평가합니다. 14건 WAPE가 모델의 감지 기준을 넘으면
원인을 진단하고 필요하면 재학습합니다. 성능 저하는 드리프트의 확정 진단이 아닙니다.

감지 기준은 2024년 하루 전 예보로 만든 14건 WAPE의 90번째 백분위수(**27.1%**)이고 재학습 모델이 이어받습니다.
2024년 자료가 없으면 2023년 구간으로, WAPE 기준이 없는 예전 모델은 검증 RMSE × 1.5로 판단합니다.

| 2025년 14건 구간 352개 (서로 겹침) | 경보 |
| --- | ---: |
| 실제 자료 | 18 (5%) |
| 합성: 이용률 8% 상한 | 247 (70%) |
| 합성: 발전량 30% 감소 | 137 (39%) |
| 합성: 9일 어긋난 예보 | 321 (91%) |

발전량이 일정하게 줄면 최근 발전 수준 보정이 스스로 따라가므로 경보가 적습니다.

재학습에는 최근 365일을 쓰며 마지막 정답 14건으로 검증하고 그 앞 28일로 후보를 고릅니다. 지역 모델은 연속 관측이 없어도 재학습할 수 있습니다.
재학습 검증용 정답 14건이 최근 45일 안에 없으면 `blocked`로 남고 알림을 보냅니다.
후보는 기존 모델보다 RMSE가 10% 이상 낮아야 교체합니다.

교체한 뒤에는 **이전 모델이라면 냈을 예측**도 매일 함께 저장합니다. 최근 14건에서 새 모델의 RMSE가 이전 모델보다 5% 넘게 크면
관측을 업로드할 때 자동으로 되돌리고 알림을 보냅니다. 비교 상태는 대시보드의 서빙 모델 상세에 표시합니다.
두 기준은 2022~2024년 자료로 정했습니다([EXPERIMENTS.md](EXPERIMENTS.md)).

### 원인 진단과 대응

성능 저하를 감지하면 관측 날씨로 계산한 **기준 발전량**과 비교해 의심 원인을 나눕니다. LLM은 쓰지 않으며,
기준은 2022년까지의 자료로 적합하고 정상 범위는 2024년 하루 전 예보로 만든 14건 구간의 5~95% 분포입니다.

| 의심 원인 | 판단 | 대응 |
| --- | --- | --- |
| `generation_shortfall` | 관측 날씨에 비해 실제 발전량이 낮음(출력 제한·설비 문제 의심) | 재학습, 운영 기록 확인 요청 |
| `generation_surplus` | 관측 날씨에 비해 실제 발전량이 높음 | 재학습, 설비·집계 기준 확인 요청 |
| `forecast_error` | 예보가 날씨와 어긋난 정도가 발전 수준의 변화보다 큼 | 재학습 보류 |
| `data_gap` | 날씨 관측이 부족함(14일 관측 모델은 예비 예측이 절반을 넘을 때도) | 재학습 보류, 관측 확인 요청 |
| `capacity_change` | 평가 기간에 설비용량이 5% 넘게 변함 | 재학습 |
| `model_drift` | 위에 해당하지 않음 | 재학습 |

보류가 7번 연속 이어지면 다음 평가에서는 재학습도 시도합니다. 진단은 의심 원인이며 확정하려면 출력 제한 기록 등이 필요합니다.
2025년에 원인을 심어 경보가 울린 구간의 진단은 이용률 상한 240 / 247, 발전량 30% 감소 137 / 137,
어긋난 예보 194 / 321이 맞았습니다. 어긋난 예보를 발전량 저하로 잘못 본 경우가 85건 있습니다.

### 1년 운영 재생

2025년 365일을 실제 서버에 하루씩 흘려 운영을 재현했습니다. 평상시에는 365일 모두, 장애 8가지를 넣었을 때는 363일 예측을 발행했습니다.
처음에는 자동 재학습이 오차를 늘렸습니다(평상시 RMSE 켬 275 / 끔 270 MWh). 교체 기준을 높이고 자동 되돌리기를 넣은 뒤에는
켜도 270 MWh로 같습니다. **손해를 막은 것이며 2025년에 재학습으로 얻은 이득은 없습니다.** 위 성능 표는 재학습 없이 처음 모델로 잰 값입니다.
방법, 장애별 대응, 찾은 문제는 [REPLAY_2025.md](REPLAY_2025.md)에 있습니다.

```bash
uv run python project/replay/run.py
```

### 2024년 6월의 발전량 변화

기준 발전량에 대한 실제 발전량의 비율이 2024년 5월 마지막 주 100%에서 6월 첫 주 73%로 한 번에 떨어졌습니다.
시간대, 맑은 날과 흐린 날, 평일과 주말에서 비슷하게 줄었고(약 23%) 설비용량은 446MW로 그대로였습니다.
한낮에만 줄어드는 출력 제한보다 **집계 대상이 달라진 것**에 가까운 모습입니다.

- 같은 날인 2024년 6월 1일에 제주 재생에너지 입찰제도가 본격 시행됐습니다.
- 자료 설명에 따르면 설비용량은 전력거래소 '시장참여설비용량(월)', 발전량은 '지역별 태양광 발전량(시간)'으로 출처가 서로 다릅니다.
- 입찰에 참여한 설비가 발전량에서만 빠졌다고 **추정**하지만, 제공기관의 공식 설명으로 확인하지는 못했습니다.

### 집계 설비용량 보정

위 변화에 맞춰 2024년 6월 1일부터의 설비용량에 **0.777**(2024년 6월 발전 수준 ÷ 1~5월 발전 수준)을 곱해 모델 입력으로 씁니다.
원본 자료, 화면, `/predict` 입력의 설비용량은 바꾸지 않습니다. 모든 모델과 원인 진단에 같은 값을 적용하고
모델과 함께 저장하므로, 보정 없이 학습한 기존 모델의 예측은 달라지지 않습니다.
학습할 때 `CAPACITY_SCOPE_FACTOR` 환경 변수로 바꿀 수 있고 `1`이면 보정하지 않습니다.
보정하면 이전 기본 모델의 2025년 과대 예측이 13.2%에서 -1.0%로 줄었습니다.
제공기관이 집계 기준을 다르게 설명하거나 자료를 고치면 이 값을 다시 정해야 합니다.

## MLflow와 시연

```bash
uv run python project/serving_app/train_and_register.py \
  --csv project/data/aggregated/jeju_solar_daily_2019_2024.csv
MODEL_SOURCE=mlflow LOADING_MODE=eager uv run uvicorn \
  serving_app.main:app --app-dir project --port 8077
uv run mlflow ui --backend-store-uri sqlite:///project/runtime/mlflow.db --port 5001
```

모델 이름은 **JejuSolarDailyPredictor**이고 운영 버전은 MLflow alias `production`으로 지정합니다.
alias가 없는 기존 저장소는 예전 `Production` stage를 읽으며, 다음 승격부터 alias를 사용합니다.
시간별 `JejuSolarPredictor`와 분리합니다.
로컬 번들은 `serving_app/models/solar-daily/`이며 모델·스케일러·메타데이터의 해시,
입력 길이·특징·일별 대상 계약을 확인합니다. 시간별 번들은 재사용하지 않습니다.
외부 명령으로 승격한 경우 서버를 재시작합니다. 자동 재학습은 즉시 캐시까지 교체합니다.

Dashboard의 Simulation에서 정상/드리프트 배치를 실행합니다. 기본은 **2024-04-28부터 14일**입니다.
정상 배치는 원본 관측값, 드리프트 배치는 일별 발전량이 **이용률 8%를 넘지 못하게** 제한한 합성 사본을 사용합니다.
맑은 날의 출력 제한을 흉내 낸 것으로, 과거 입력·정답·재학습에 같은 변환을 적용합니다.
기본 구간은 정상과 저하의 차이를 보여 주기 위해 선택한 시연 구간이며 테스트 성능 근거나 게이트 통과 보장은 아닙니다.

감지 → 재학습 → 같은 구간 검증까지 실행하며 **운영 모델은 교체하지 않습니다**.
게이트를 통과한 후보는 `JejuSolarDailyPredictor-Demo`에만 등록하고 로딩·추론을 확인합니다.
시연 데이터로 학습한 후보는 운영 승격 단계에서도 거부합니다. 원본 CSV는 수정하지 않으며 결과는 `runtime/solar_daily_simulation.jsonl`에 보존합니다.
수동 과거 리플레이 API와 시간 경계를 지정하는 수동 학습 화면은 제공하지 않습니다.

이전 버전의 시연으로 합성 데이터 모델이 이미 Production이 되었다면(대시보드에 안내 표시)
서버를 멈추고 이전 버전을 다시 Production으로 지정한 뒤 시작합니다. `"1"`은 되돌릴 버전입니다.

```bash
uv run python -c 'from mlflow import MlflowClient; MlflowClient("sqlite:///project/runtime/mlflow.db").set_registered_model_alias("JejuSolarDailyPredictor", "production", "1")'
```

```bash
uv run python project/scripts/simulate_drift.py --target container --scenario both
```

CLI는 `--target local|container|both`, `--scenario normal|drift|both`, `--start YYYY-MM-DD`를 지원합니다.
같은 원본 해시인 경우에만 데이터가 같은 비교로 표시합니다.

## 문제 알림

`ALERT_WEBHOOK_URL`에 Slack Incoming Webhook 주소를 설정하면 다음을 알립니다. 같은 알림은 하루 한 번만 보냅니다.
Discord는 웹훅 주소 끝에 `/slack`을 붙이면 됩니다. 주소는 비밀이므로 Git에 올리지 마세요.

- 예측을 발행하지 못했거나 예비 모델로 발행함, 자동 예측 오류 (`AUTO_FORECAST=1`일 때)
- 실제 발전량이 3일 넘게 올라오지 않음 (`AUTO_FORECAST=1`일 때, 새로 늦어진 날과 7일 뒤에만)
- 성능 저하 감지와 재학습 결과, 운영 모델 되돌리기(자동·수동)와 자동 되돌리기 실패

```bash
ALERT_WEBHOOK_URL=웹훅-주소 uv run python project/scripts/send_test_alert.py
```

## 이전 모델로 되돌리기

자동 재학습으로 교체한 모델이 이전 모델보다 나쁘면 자동으로 되돌립니다. 직접 되돌리려면
대시보드의 모델 이력에서 **되돌리기**를 누르거나 API를 호출합니다. 예전에 운영했던 버전만 가능하며,
로딩과 추론을 확인한 뒤 서버 재시작 없이 바뀝니다. 되돌린 모델의 성능 감시는 새 예측부터 다시 셉니다.

```bash
curl -X POST http://localhost:8077/models/rollback \
  -H 'Content-Type: application/json' -H "X-API-Key: $API_KEY" -d '{"version":"1"}'
```

## API 키

`API_KEY`를 설정하면 업로드·예측·시연 등 상태를 바꾸는 모든 요청과 `/logs` 조회에
`X-API-Key` 헤더가 필요합니다. 대시보드에서는 System 탭에 키를 입력합니다. 나머지 조회 화면은 공개됩니다.
설정하지 않으면 인증 없이 실행되므로 내 컴퓨터에서만 사용하세요.

```bash
API_KEY=원하는-키 uv run uvicorn serving_app.main:app --app-dir project --port 8077
```

시연 CLI도 같은 `API_KEY` 환경 변수를 읽습니다. 키는 암호화되지 않은 HTTP로도 전송되므로
외부에 공개할 때는 HTTPS 프록시 뒤에 두세요.

## Docker

```bash
docker compose -f project/serving_app/docker-compose.yml up --build -d
docker compose -f project/serving_app/docker-compose.yml logs -f serving-app
```

[컨테이너 Dashboard](http://localhost:8099/)에서 확인합니다. 기본으로 이 컴퓨터에서만 접속할 수 있습니다.
다른 기기에서 접속하려면 `API_KEY=원하는-키 BIND_ADDRESS=0.0.0.0`을 앞에 붙여 실행합니다.
`AUTO_PREPARE=1`, `MODEL_SOURCE=mlflow`가 기본입니다. 처음에는 일별 모델을 학습·검증·등록하고,
기존 일별 Production이 있으면 재시작 시 재사용합니다. 게이트 미통과 시 시작을 중단합니다.
기존 시간별 모델이 있는 볼륨도 일별 모델 이름·예측 DB·시연 로그가 분리되어 공존합니다.
업로드 폴더는 호스트와 공유하고 MLflow와 이력은 `solar-runtime`에 보존합니다.
호스트 DB에는 호스트 경로가 있으므로 컨테이너에 DB 파일만 복사하지 마세요.
컨테이너는 업로드 폴더 소유자의 권한으로 실행합니다(소유자가 root이면 UID 1000).
`/health`는 서버 응답 여부, `/ready`는 예측 모델이 준비됐는지(아니면 503)를 알려 줍니다.
운영 로그는 5MB씩 최대 4개, 요청 로그는 5MB씩 2개, 서버가 이름을 붙인 업로드는 최근 30개만 보관합니다.
직접 넣어 둔 CSV는 지우지 않습니다. `docker compose down -v`는 저장 볼륨까지 삭제합니다.

`MODEL_SOURCE=local`도 지원하며 로컬 일별 번들이 없으면 `runtime/bootstrap-solar-daily`에 준비합니다.
이 모드에서는 운영 자동 재학습이 차단됩니다. API 요청 지표는 실제 요청의 시간 단위를 유지합니다.

## 검사

```bash
uv run python -m unittest discover -s tests -v
node tests/dashboard_ui.cjs
uv run ruff check project tests
uv run ruff format --check project tests
```
