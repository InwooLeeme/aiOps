"""2025년 365일을 실제 서버에 하루씩 흘려 운영을 재현한다.

실제 운영 기록이 아니라 재생이다. 서비스 코드를 별도 폴더에 복사해 돌리므로 지금 쓰는
모델, 업로드, 예측 기록은 바뀌지 않는다. 복사본에는 2025년 관측과 예보 파일을 넣지 않고
그날까지의 값만 업로드 API와 예보 API 자리로 넘겨준다.

    uv run python project/replay/run.py --scenario both
"""

import argparse
import csv
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import fmean

import requests

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from data.daily_features import COLUMN_MAP, load_rows  # noqa: E402

from replay import incidents as cases  # noqa: E402
from replay.scoring import summarize  # noqa: E402

HISTORY = PROJECT / "data/aggregated/jeju_solar_daily_2019_2024.csv"
OBSERVED = PROJECT / "data/aggregated/jeju_solar_daily_2025.csv"
FORECASTS = PROJECT / "data/weather/jeju_region_day_ahead_2025.csv"
# 서버 복사본에 넣지 않는 것: 기존 실행 결과와 2025년 정답·예보
EXCLUDED = ("runtime", "logs", "uploads", "models", "replay", "__pycache__")
EXCLUDED_FILES = (OBSERVED.name, FORECASTS.name)
SCENARIOS = {"normal": (), "incidents": cases.INCIDENTS}
COLUMNS = [*COLUMN_MAP.values(), "granularity"]


def fill_wind(rows: list[dict], past: list[dict]) -> list[dict]:
    """2025년 자료에 없는 풍속은 2019~2024년의 같은 달 평균으로 대신한다."""
    monthly = {
        month: fmean(
            r["wind_speed"]
            for r in past
            if r["timestamp"][5:7] == month and r["wind_speed"] is not None
        )
        for month in (f"{m:02d}" for m in range(1, 13))
    }
    return [{**r, "wind_speed": monthly[r["timestamp"][5:7]]} for r in rows]


def to_csv(rows: list[dict]) -> bytes:
    stream = io.StringIO()
    writer = csv.DictWriter(stream, COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({**row, "granularity": "daily"})
    return stream.getvalue().encode()


class World:
    """그날까지 공개된 관측만 내어 주는 바깥세상."""

    def __init__(self, past, observed, incidents=()):
        self.past = past
        self.incidents = incidents
        self.rows = {}
        for row in observed:
            day = date.fromisoformat(row["timestamp"][:10])
            self.rows[day] = cases.observed_row(row, day, incidents)

    def until(self, last: date) -> list[dict]:
        return self.past + [
            row for day, row in sorted(self.rows.items()) if row and day <= last
        ]

    def actual(self, day: date) -> float | None:
        if row := self.rows.get(day):
            return row["generation_mwh"]
        stamp = datetime(day.year, day.month, day.day).isoformat()
        return next(
            (r["generation_mwh"] for r in self.past if r["timestamp"] == stamp), None
        )


def bad_files(rows: list[dict], today: date) -> dict[str, bytes]:
    last = rows[-1]
    future = datetime(today.year, today.month, today.day) + timedelta(days=1)
    return {
        "broken": b"\xff\xfe\x00 not a csv",
        "unit_error": to_csv(
            [*rows[:-1], {**last, "generation_mwh": last["generation_mwh"] * 1000}]
        ),
        "future_date": to_csv([*rows, {**last, "timestamp": future.isoformat()}]),
    }


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Service:
    """복사본에서 도는 실제 서버 프로세스."""

    def __init__(self, workdir: Path, fixed_model=False):
        # 서비스는 로컬 모델일 때 감지와 진단만 하고 재학습하지 않는다.
        self.model_source = "local" if fixed_model else "mlflow"
        self.root = workdir / "project"
        self.control = workdir / "control.json"
        self.events_path = workdir / "events.jsonl"
        self.output = workdir / "server.log"
        self.port = free_port()
        self.process = None

    def prepare(self, seed: bytes) -> None:
        ignore = shutil.ignore_patterns(*EXCLUDED, *EXCLUDED_FILES)
        shutil.copytree(PROJECT, self.root, ignore=ignore)
        (self.root / "replay").mkdir()
        for name in ("__init__.py", "server.py"):
            shutil.copy2(PROJECT / "replay" / name, self.root / "replay" / name)
        uploads = self.root / "data/uploads"
        uploads.mkdir()
        (uploads / "solar_seed.csv").write_bytes(seed)
        self.events_path.touch()

    def set(self, now: datetime, forecast="ok", shift_days=0) -> None:
        temporary = self.control.with_suffix(".tmp")
        state = {
            "now": now.isoformat(),
            "forecast": forecast,
            "shift_days": shift_days,
        }
        temporary.write_text(json.dumps(state), encoding="utf-8")
        os.replace(temporary, self.control)

    def start(self) -> None:
        # 사용자의 실제 키, 알림 주소, 저장소가 재생에 쓰이지 않게 한다.
        dropped = (
            "API_KEY",
            "ALERT_WEBHOOK_URL",
            "MLFLOW_TRACKING_URI",
            "CAPACITY_SCOPE_FACTOR",
        )
        env = {k: v for k, v in os.environ.items() if k not in dropped}
        env |= {
            "PYTHONPATH": str(self.root),
            "MODEL_SOURCE": self.model_source,
            "LOADING_MODE": "eager",
            "AUTO_PREPARE": "1",
            "AUTO_FORECAST": "0",  # 가상 시각에 맞춰 재생기가 직접 확인시킨다.
            "TF_CPP_MIN_LOG_LEVEL": "3",
            "MLFLOW_DISABLE_TELEMETRY": "true",
            "REPLAY_CONTROL": str(self.control),
            "REPLAY_EVENTS": str(self.events_path),
            "REPLAY_FORECASTS": str(FORECASTS),
            "REPLAY_PORT": str(self.port),
        }
        with self.output.open("a") as log:
            self.process = subprocess.Popen(
                [sys.executable, "-m", "replay.server"],
                cwd=self.root,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"서버가 종료됐습니다. {self.output}를 확인하세요")
            try:
                if self.request("GET", "/ready").ok:
                    return
            except requests.ConnectionError:
                pass
            time.sleep(0.5)
        raise RuntimeError(f"서버가 준비되지 않았습니다. {self.output}를 확인하세요")

    def kill(self) -> None:
        self.process.send_signal(signal.SIGKILL)
        self.process.wait()

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.kill()

    def request(self, method, path, **kwargs):
        url = f"http://127.0.0.1:{self.port}{path}"
        return requests.request(method, url, timeout=300, **kwargs)

    def upload(self, raw: bytes):
        return self.request("POST", "/data/upload", files={"file": ("a.csv", raw)})

    def poll(self) -> dict | None:
        response = self.request("POST", "/replay/poll")
        response.raise_for_status()
        return response.json()["forecast"]

    def last_evaluation(self) -> dict:
        response = self.request("GET", "/predictions/recent")
        response.raise_for_status()
        return response.json()["last_evaluation"] or {}

    def data_file(self) -> str | None:
        return self.request("GET", "/data/status").json().get("filename")

    def events(self) -> list[dict]:
        lines = self.events_path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]


def compact(evaluation: dict) -> dict:
    check = evaluation["check"]
    trained = check.get("retraining") or {}
    return {
        "cutoff": evaluation["cutoff_timestamp"],
        "model_version": evaluation["model_version"],
        "status": check["status"],
        "wape_pct": check.get("wape_pct"),
        "threshold": check.get("threshold"),
        "cause": (check.get("diagnosis") or {}).get("cause"),
        "retraining": trained.get("status"),
        "promoted_version": trained.get("served_model_version")
        if trained.get("promoted")
        else None,
    }


def wait_training(service, cutoff: str) -> dict:
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        last = service.last_evaluation()
        if last.get("cutoff_timestamp") == cutoff and "check" in last:
            time.sleep(0.2)  # 결과를 저장한 직후 학습 스레드가 잠금을 푼다.
            return last
        time.sleep(0.2)
    raise RuntimeError(f"{cutoff} 재학습이 끝나지 않았습니다")


def play_day(service, world: World, today: date, state: dict) -> dict:
    """운영의 하루: 00:02 업로드와 평가, 00:05부터 5분마다 자동 예측 확인."""
    active = lambda kind: cases.active(today, kind, world.incidents)  # noqa: E731
    midnight = datetime(today.year, today.month, today.day)
    shift = cases.FORECAST_SHIFT_DAYS if active("forecast_shift") else 0
    yesterday = today - timedelta(days=1)
    result = {
        "date": today.isoformat(),
        "actual": world.actual(today),
        "previous_actual": world.actual(yesterday),
        "bad_uploads": [],
        "upload": "skipped",
        "evaluation": None,
        "crash": None,
    }

    service.set(midnight + timedelta(minutes=2), shift_days=shift)
    if not active("upload_missing"):
        rows = world.until(yesterday)
        if active("bad_csv"):
            for name, raw in bad_files(rows, today).items():
                before = service.data_file()
                status = service.upload(raw).status_code
                kept = service.data_file() == before
                result["bad_uploads"].append(
                    {"name": name, "status": status, "data_kept": kept}
                )
        response = service.upload(to_csv(rows))
        response.raise_for_status()
        feedback = response.json()["feedback"]
        result["upload"] = feedback["status"]
        if feedback["status"] == "training":
            if active("crash") and not state.get("crashed"):
                running = service.last_evaluation().get("status") == "running"
                service.kill()
                started = time.monotonic()
                service.start()
                state["crashed"] = True
                result["crash"] = {
                    "during_training": running,
                    "restart_seconds": round(time.monotonic() - started, 1),
                }
            else:
                last = wait_training(service, feedback["cutoff_timestamp"])
                result["evaluation"] = compact(last)
        elif feedback["status"] == "evaluated":
            result["evaluation"] = compact(feedback)

    issued, minute = None, 5
    while minute < 60 and issued is None:
        down = active("forecast_down") or (
            active("forecast_down_until_0030") and minute < 30
        )
        now = midnight + timedelta(minutes=minute)
        service.set(now, "down" if down else "ok", shift)
        issued = service.poll()
        if issued is None:
            minute += 5
    service.set(midnight + timedelta(hours=1), shift_days=shift)
    service.poll()  # 0시대가 끝난 뒤의 미발행·관측 지연 점검
    result |= {
        "predicted": issued["predicted"] if issued else None,
        "kind": issued["kind"] if issued else None,
        "model_version": issued["model_version"] if issued else None,
        "counted": bool(issued["monitoring_eligible"]) if issued else None,
        "issued_at": f"00:{minute:02d}" if issued else None,
    }
    return result


def replay(name, workdir: Path, start: date, count: int, fixed_model=False) -> dict:
    past = load_rows(HISTORY)
    observed = fill_wind(load_rows(OBSERVED), past)
    world = World(past, observed, SCENARIOS[name])
    service = Service(workdir, fixed_model)
    service.prepare(to_csv(world.until(start - timedelta(days=1))))
    service.set(datetime(start.year, start.month, start.day))
    days, state, began = [], {}, time.monotonic()
    try:
        service.start()
        for i in range(count):
            days.append(play_day(service, world, start + timedelta(days=i), state))
            if (i + 1) % 30 == 0 or i + 1 == count:
                spent = time.monotonic() - began
                print(f"[{name}] {i + 1}/{count}일 ({spent:.0f}초)", flush=True)
        events = service.events()
    finally:
        service.stop()
    return {
        "scenario": name,
        "fixed_model": fixed_model,
        "incidents": [
            {
                "name": i.name,
                "start": i.start.isoformat(),
                "end": i.end.isoformat(),
                "description": i.description,
            }
            for i in world.incidents
        ],
        "summary": summarize(days, events, world.incidents),
        "days": days,
        "alerts": [
            {"now": e["now"], "message": e["message"].removeprefix("[알림] ")}
            for e in events
            if e["message"].startswith("[알림]")
        ],
    }


def differences(before, after, prefix="") -> list[str]:
    """값이 달라진 항목만 "이름: 이전 → 지금"으로 나열한다."""
    if isinstance(before, dict) and isinstance(after, dict):
        return [
            line
            for key in sorted({*before, *after})
            for line in differences(before.get(key), after.get(key), f"{prefix}{key}.")
        ]
    return [] if before == after else [f"{prefix[:-1]}: {before} → {after}"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=(*SCENARIOS, "both"), default="both")
    parser.add_argument("--start", type=date.fromisoformat, default=date(2025, 1, 1))
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--output", type=Path, help="결과 폴더(없는 폴더여야 함)")
    parser.add_argument(
        "--fixed-model", action="store_true", help="재학습 없이 처음 모델로 계속 운영"
    )
    parser.add_argument("--compare", type=Path, help="비교할 이전 결과 폴더")
    args = parser.parse_args(argv)
    if not (
        date(2025, 1, 1) <= args.start
        and args.days > 0
        and args.start + timedelta(days=args.days - 1) <= date(2025, 12, 31)
    ):
        parser.error("2025년 안의 기간이어야 합니다")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = (args.output or PROJECT / "runtime/replay" / stamp).resolve()
    output.mkdir(parents=True)
    names = list(SCENARIOS) if args.scenario == "both" else [args.scenario]

    def one(name):
        result = replay(name, output / name, args.start, args.days, args.fixed_model)
        path = output / f"{name}.json"
        text = json.dumps(result, ensure_ascii=False, indent=1)
        path.write_text(text + "\n", encoding="utf-8")
        return result["summary"]

    with ThreadPoolExecutor(len(names)) as pool:
        results = dict(zip(names, pool.map(one, names), strict=True))
    print(json.dumps(results, ensure_ascii=False, indent=1))
    for name in names if args.compare else ():
        before = json.loads((args.compare / f"{name}.json").read_text("utf-8"))
        print(f"[{name}] 이전 → 지금")
        for line in differences(before["summary"], results[name]):
            print(f"  {line}")
    print(f"결과: {output}")


if __name__ == "__main__":
    main()
