# 저장소 project/ 디렉터리를 build context로 사용합니다.
# 최초 실행 시 영속 런타임에 모델을 준비하고 이후에는 재사용합니다.
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY serving_app/ serving_app/
COPY data/ data/
COPY scripts/ scripts/
# 볼륨을 붙이지 않아도 일반 사용자가 쓸 수 있는 폴더를 준비한다.
RUN mkdir -p data/uploads runtime logs
ENV HOME=/tmp
EXPOSE 8099
ENV MODEL_SOURCE=mlflow
ENV AUTO_PREPARE=1
ENV LOADING_MODE=eager
# 빈 볼륨에서는 첫 학습이 끝난 뒤 응답하므로 시작 시간을 넉넉히 둔다.
HEALTHCHECK --interval=10s --timeout=5s --start-period=300s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8099/ready', timeout=4)"]
ENTRYPOINT ["sh", "serving_app/entrypoint.sh"]
CMD ["uvicorn", "serving_app.main:app", "--host", "0.0.0.0", "--port", "8099"]
