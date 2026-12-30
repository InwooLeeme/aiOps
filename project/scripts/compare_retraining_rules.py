"""모델 교체 기준과 자동 되돌리기 조건을 2022~2024년 자료로 비교합니다.

2025년은 최종 확인용이므로 읽지 않습니다. 해마다 그 전해까지의 자료로 처음 모델을 만들고
하루씩 예측, 감지, 진단, 재학습, 교체를 재현합니다. 감지·진단·학습은 서비스 코드입니다.
2024년은 하루 전에 발표된 예보, 2022~2023년은 저장된 과거 예보를 씁니다.

선택 규칙(실행 전에 고정): 자료를 바꾸지 않은 해마다 재학습하지 않을 때보다 RMSE가
1% 넘게 늘지 않는 방식 중, 모든 상황의 RMSE 비율 평균이 가장 낮은 것.
"""

import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import weather
from data.capacity import FACTOR, NO_SCOPE, SINCE, CapacityScope
from data.daily_features import load_rows, parse_timestamp
from serving_app import diagnosis, fallback, reference, regional
from serving_app.config import MAX_CONSECUTIVE_HOLDS, RETRAIN_COOLDOWN_DAYS
from serving_app.monitoring.drift_detector import (
    assess_drift,
    calibrate_wape_threshold,
)

DATA = Path(__file__).resolve().parents[1] / "data"
SCOPE = CapacityScope(SINCE, FACTOR)
# 이름: (설비용량 보정, 발전량을 바꾸는 방식, 시작 월일, 끝 월일)
SCENARIOS = {
    "normal": (SCOPE, None, "", ""),
    "limit_46days": (SCOPE, "limit", "05-01", "06-15"),
    "limit_permanent": (SCOPE, "limit", "04-01", "12-31"),
    "drop_30pct": (SCOPE, "drop", "04-01", "12-31"),
}
# 2024년 6월의 실제 발전량 변화를 보정하지 않은 상황. 실제로 있었던 구조 변화다.
UNCORRECTED = "uncorrected_2024"


def lookup(stamp):
    return weather.lookup_day_ahead(stamp) or weather.lookup_region(stamp)


def rmse(errors) -> float:
    return float(np.sqrt(np.mean(np.square(errors))))


def scenario_rows(rows, year, name):
    scope, kind, start, end = SCENARIOS.get(name, (NO_SCOPE, None, "", ""))
    result = []
    for source in rows:
        row = dict(source)
        day = row["timestamp"][:10]
        if kind and f"{year}-{start}" <= day <= f"{year}-{end}":
            value, capacity = row["generation_mwh"], row["capacity_mw"]
            if value is not None and kind == "drop":
                row["generation_mwh"] = value * 0.7
            elif value is not None and capacity is not None:
                row["generation_mwh"] = min(value, capacity * 24 * 0.08)
        result.append(row)
    return result, scope


class Case:
    """한 해, 한 상황의 자료와 처음 모델."""

    def __init__(self, rows, year, name):
        self.year, self.name = year, name
        rows, scope = scenario_rows(rows, year, name)
        self.rows = [r for r in rows if r["timestamp"] < f"{year + 1}"]
        fit_end, middle = f"{year - 1}-01-01", f"{year - 1}-07-01"
        weights = reference.fit_weights(
            [r for r in self.rows if r["timestamp"] < fit_end], scope
        )
        self.data = fallback.samples(self.rows, weights, scope=scope, lookup=lookup)
        self.by_day = {s.timestamp: s for s in self.data}
        held = [s for s in self.data if fit_end <= s.timestamp < f"{year}-01-01"]
        self.first = fallback.fit(
            [s for s in self.data if s.timestamp < fit_end],
            [s for s in held if s.timestamp < middle],
            weights,
            scope=scope,
        )
        self.threshold = calibrate_wape_threshold(self.first.records(held))
        self.diagnosis = diagnosis.fit(
            self.rows, self.first, fit_end, f"{year}-01-01", scope, lookup=lookup
        )
        self.with_baselines = regional.with_baselines(self.data, self.rows)
        self.days = [s for s in self.data if s.timestamp >= f"{year}-01-01"]

    def recent_rows(self, day):
        """진단이 읽는 최근 자료. 가장 오래된 값은 90일 전 설비용량이다."""
        oldest = (parse_timestamp(day) - timedelta(days=150)).isoformat()
        return [r for r in self.rows if oldest <= r["timestamp"] <= day]

    def refit(self, cutoff_day, validation_size):
        """서비스의 재학습과 같은 구간: 최근 365일, 선택 28일, 마지막 검증 구간."""
        end = parse_timestamp(cutoff_day)
        first = (end - timedelta(days=364)).isoformat()
        data = regional.part(self.with_baselines, lambda t: first <= t <= cutoff_day)
        span = validation_size * 2 + 17
        oldest = (end - timedelta(days=span - 1)).isoformat()
        gate = [t for t in data["timestamps"] if t >= oldest][-validation_size:]
        if len(gate) < validation_size:
            return None
        start = gate[0]
        select = (parse_timestamp(start) - timedelta(days=28)).isoformat()
        train = regional.part(data, lambda t: t < select)["samples"]
        selection = regional.part(data, lambda t: select <= t < start)["samples"]
        if len(train) < regional.MIN_TRAINING_SAMPLES or not selection:
            return None
        model = fallback.fit(
            train, selection, self.first.reference, scope=self.first.scope
        )
        return model, regional.part(data, lambda t: t >= start)


def play(case, policy) -> dict:
    size, improvement, back_days, back_margin = policy
    current = {"model": case.first, "parent": None, "seen": f"{case.year - 1}-12-31"}
    errors, swaps, backs = [], [], []
    records, compared, history = [], [], []
    for sample in case.days:
        day = sample.timestamp
        predicted = float(current["model"].predict_many([sample])[0])
        errors.append(predicted - sample.actual)
        records.append(
            {"timestamp": day, "actual": sample.actual, "predicted": predicted}
        )
        if size is None:
            continue
        # 교체된 모델은 이전 모델이라면 냈을 예측과 계속 비교한다.
        if current["parent"] and back_days:
            other = float(current["parent"]["model"].predict_many([sample])[0])
            compared.append((predicted - sample.actual, other - sample.actual))
            recent = np.asarray(compared[-back_days:])
            if len(recent) == back_days and rmse(recent[:, 0]) > rmse(recent[:, 1]) * (
                1 + back_margin
            ):
                backs.append(day[:10])
                current = current["parent"]
                records, compared, history = [], [], []
                continue
        check = assess_drift(records, case.threshold, "wape")
        if check["status"] != "performance_degraded":
            history.append((day, None))
            continue
        since = parse_timestamp(day) - timedelta(days=RETRAIN_COOLDOWN_DAYS)
        if any(s == "rejected" and parse_timestamp(d) > since for d, s in history):
            history.append((day, "cooldown"))
            continue
        window = records[-14:]
        cause = diagnosis.diagnose(
            window,
            case.recent_rows(day),
            {"diagnosis": case.diagnosis, "model_type": "regional"},
        )
        held = [s for _, s in history[-MAX_CONSECUTIVE_HOLDS:]]
        force = held == ["skipped"] * MAX_CONSECUTIVE_HOLDS
        if cause and cause["action"] != diagnosis.RETRAIN and not force:
            history.append((day, "skipped"))
            continue
        fitted = case.refit(day, size)
        if fitted is None or fitted[1]["timestamps"][0] <= current["seen"]:
            history.append((day, "blocked"))
            continue
        candidate, gate = fitted
        truth = np.asarray(gate["y"])
        score = rmse(candidate.predict_many(gate["samples"]) - truth)
        limit = min(
            rmse(np.asarray(gate["persistence"]) - truth),
            rmse(np.asarray(gate["weekly_mean"]) - truth),
            rmse(current["model"].predict_many(gate["samples"]) - truth)
            * (1 - improvement),
        )
        if score < limit:
            swaps.append(day[:10])
            current = {"model": candidate, "parent": current, "seen": day}
            records, compared, history = [], [], []
        else:
            history.append((day, "rejected"))
    return {"rmse": rmse(errors), "swaps": swaps, "rollbacks": backs}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="상황별 결과도 출력")
    args = parser.parse_args(argv)
    rows = load_rows(DATA / "aggregated" / "jeju_solar_daily_2019_2024.csv")
    names = [(y, n) for y in (2022, 2023, 2024) for n in SCENARIOS]
    cases = [Case(rows, *key) for key in [*names, (2024, UNCORRECTED)]]
    fixed = [play(c, (None, 0, None, 0))["rmse"] for c in cases]
    unchanged = [i for i, c in enumerate(cases) if c.name in ("normal", UNCORRECTED)]
    policies = [
        policy
        for policy in itertools.product(
            (14, 28, 42), (0.05, 0.10, 0.15, 0.20), (None, 14, 28), (0.0, 0.05)
        )
        if policy[2] or not policy[3]
    ]
    with ProcessPoolExecutor() as pool:
        jobs = [[pool.submit(play, c, p) for c in cases] for p in policies]
        outcomes = [[job.result() for job in row] for row in jobs]
    results = []
    for policy, played in zip(policies, outcomes, strict=True):
        ratios = [p["rmse"] / f for p, f in zip(played, fixed, strict=True)]
        results.append(
            {
                "validation": policy[0],
                "improvement": policy[1],
                "rollback_days": policy[2],
                "rollback_margin": policy[3],
                "mean_ratio": float(np.mean(ratios)),
                "worst_ratio": max(ratios),
                "worst_unchanged": max(ratios[i] for i in unchanged),
                "swaps": sum(len(p["swaps"]) for p in played),
                "rollbacks": sum(len(p["rollbacks"]) for p in played),
                "cases": {
                    f"{c.year}/{c.name}": {**p, "fixed": f, "ratio": r}
                    for c, p, f, r in zip(cases, played, fixed, ratios, strict=True)
                },
            }
        )
    results.sort(key=lambda r: (r["worst_unchanged"] > 1.01, r["mean_ratio"]))
    for result in results:
        if not args.details:
            result.pop("cases")
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
