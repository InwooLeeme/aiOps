"""재생 결과 채점. 기준은 첫 실행 전에 고정했다."""

import math
from collections import Counter
from datetime import date, timedelta

# 장애가 끝나도 14건 평가 구간에 장애 날짜가 남는다.
# 그동안의 경보는 오경보로 세지 않는다.
TAIL_DAYS = 14
EXPECTED_CAUSE = {
    "curtailment": "generation_shortfall",
    "wrong_forecast": "forecast_error",
}
ALERTS = {
    "missed": "예측을 발행하지 못했습니다",
    "fallback": "관측이 부족한 상태로 발행",
    "overdue": "올라오지 않았습니다",
    "degraded": "성능 저하 감지",
    "rolled_back": "자동으로 되돌렸습니다",
    "error": "오류가 발생했습니다",
}


def errors(pairs) -> dict:
    """(예측, 실제) 쌍의 RMSE와 WAPE."""
    if not pairs:
        return {"n": 0, "rmse": None, "wape_pct": None}
    total = sum(actual for _, actual in pairs)
    return {
        "n": len(pairs),
        "rmse": math.sqrt(sum((p - a) ** 2 for p, a in pairs) / len(pairs)),
        "wape_pct": 100 * sum(abs(p - a) for p, a in pairs) / total if total else None,
    }


def alert_kind(message: str) -> str:
    return next((k for k, text in ALERTS.items() if text in message), "other")


def degraded(day: dict) -> bool:
    evaluation = day.get("evaluation")
    return bool(evaluation) and evaluation["status"] == "performance_degraded"


def score_incident(incident, days) -> dict:
    """감지까지 걸린 날은 장애가 처음 섞인 관측 날짜부터 센다."""
    alarms = [
        d
        for d in days
        if degraded(d)
        and incident.start <= date.fromisoformat(d["evaluation"]["cutoff"][:10])
        and date.fromisoformat(d["evaluation"]["cutoff"][:10]) <= incident.end
    ]
    first = alarms[0]["evaluation"]["cutoff"][:10] if alarms else None
    expected = EXPECTED_CAUSE[incident.name]
    return {
        "days": (incident.end - incident.start).days + 1,
        "detected_after_days": (date.fromisoformat(first) - incident.start).days + 1
        if first
        else None,
        "alarms": len(alarms),
        "causes": dict(Counter(d["evaluation"]["cause"] for d in alarms)),
        "correct_cause": sum(d["evaluation"]["cause"] == expected for d in alarms),
    }


def summarize(days: list[dict], events: list[dict], incidents=()) -> dict:
    issued = [d for d in days if d["predicted"] is not None]
    known = [d for d in issued if d["actual"] is not None]
    baseline = [d for d in known if d["previous_actual"] is not None]
    evaluations = [d["evaluation"] for d in days if d.get("evaluation")]
    training = Counter(e["retraining"] for e in evaluations if e["retraining"])
    drifts = [i for i in incidents if i.name in EXPECTED_CAUSE]

    def affected(d) -> bool:
        cutoff = date.fromisoformat(d["evaluation"]["cutoff"][:10])
        return any(
            i.start <= cutoff <= i.end + timedelta(days=TAIL_DAYS) for i in drifts
        )

    alerts = Counter(
        alert_kind(e["message"]) for e in events if e["message"].startswith("[알림]")
    )
    clean = [d for d in days if d.get("evaluation") and not affected(d)]
    return {
        "days": len(days),
        "issued": len(issued),
        "issued_pct": 100 * len(issued) / len(days) if days else None,
        "issued_by_kind": dict(Counter(d["kind"] for d in issued)),
        "missed_days": [d["date"] for d in days if d["predicted"] is None],
        "accuracy": errors([(d["predicted"], d["actual"]) for d in known]),
        "model_on_baseline_days": errors(
            [(d["predicted"], d["actual"]) for d in baseline]
        ),
        "persistence": errors([(d["previous_actual"], d["actual"]) for d in baseline]),
        "evaluations": len(evaluations),
        "degraded": sum(degraded(d) for d in days),
        "false_alarms": sum(degraded(d) for d in clean),
        "clean_evaluations": len(clean),
        "retraining": dict(training),
        "promotions": [
            {"date": d["date"], "version": d["evaluation"]["promoted_version"]}
            for d in days
            if d.get("evaluation") and d["evaluation"]["promoted_version"]
        ],
        "rollbacks": [d["date"] for d in days if d.get("upload") == "rolled_back"],
        "alerts": dict(alerts),
        "alert_days": len(
            {e["now"][:10] for e in events if e["message"].startswith("[알림]")}
        ),
        "bad_uploads": sum(len(d["bad_uploads"]) for d in days),
        "bad_uploads_rejected": sum(
            r["status"] == 422 and r["data_kept"]
            for d in days
            for r in d["bad_uploads"]
        ),
        "crashes": [
            {"date": d["date"], **d["crash"], "predicted": d["predicted"] is not None}
            for d in days
            if d.get("crash")
        ],
        "incidents": {i.name: score_incident(i, days) for i in drifts},
    }
