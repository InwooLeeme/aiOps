import type { Day, Run } from "./types.ts";

export const CAUSES: Record<string, string> = {
  generation_shortfall: "날씨에 비해 발전량이 낮음",
  generation_surplus: "날씨에 비해 발전량이 높음",
  forecast_error: "예보가 어긋남",
  data_gap: "관측 부족",
  capacity_change: "설비용량 변화",
  model_drift: "모델이 최근 패턴과 맞지 않음",
};

const RETRAINING: Record<string, string> = {
  promoted: "재학습한 모델로 교체",
  gate_rejected: "재학습 후보가 검증에서 탈락해 기존 모델 유지",
  cooldown: "최근 탈락한 후보가 있어 재학습 대기",
  skipped: "재학습으로 해결되지 않는 원인이라 보류",
};

export interface Step {
  time: string;
  text: string;
  detail?: string;
  tone?: "warning" | "critical";
}

const percent = (value: number, digits = 1) => `${value.toFixed(digits)}%`;

/** 하루의 기록을 일어난 순서대로 풀어 쓴다. */
export function steps(run: Run, day: Day): Step[] {
  const result: Step[] = [];
  if (day.badUploads) {
    result.push({
      time: "00:02",
      text: `잘못된 파일 ${day.badUploads}건을 거부`,
      detail: "기존 자료는 그대로 유지",
      tone: "warning",
    });
  }
  if (day.upload === "skipped") {
    result.push({ time: "00:02", text: "전날 발전량이 올라오지 않음", tone: "warning" });
  } else {
    result.push({ time: "00:02", text: "전날까지의 발전량을 받음" });
  }
  if (day.restartSeconds !== undefined) {
    result.push({
      time: "00:02",
      text: "재학습 중 서버가 강제 종료됨",
      detail: `${day.restartSeconds}초 뒤 다시 시작`,
      tone: "critical",
    });
  }
  const check = day.evaluation;
  if (check) {
    // 반올림하면 기준과 같아 보이는 날은 한 자리 더 보여 준다.
    const digits = percent(check.wape) === percent(check.threshold) ? 2 : 1;
    const score = `최근 14건 오차율 ${percent(check.wape, digits)}, 감지 기준 ${percent(check.threshold, digits)}`;
    result.push(
      check.degraded
        ? {
            time: "00:02",
            text: `성능 저하 감지: ${CAUSES[check.cause ?? ""] ?? "원인 미상"}`,
            detail: `${score}. ${RETRAINING[check.retraining ?? ""] ?? "재학습하지 않음"}`,
            tone: "warning",
          }
        : { time: "00:02", text: "성능 정상", detail: score },
    );
  }
  if (day.upload === "rolled_back") {
    const alert = run.alerts.find((a) => a.date === day.date && a.message.includes("되돌렸"));
    result.push({
      time: "00:02",
      text: "이전 모델로 자동으로 되돌림",
      detail: alert?.message.match(/\((.+)\)/)?.[1],
      tone: "critical",
    });
  }
  if (day.predicted === undefined) {
    result.push({
      time: "01:00",
      text: "예측을 발행하지 못함",
      detail: "0시대 내내 기상예보를 받지 못해 알림 발송",
      tone: "critical",
    });
  } else {
    result.push({
      time: day.issuedAt ?? "00:05",
      text: day.kind === "fallback" ? "예비 방식으로 예측 발행" : "그날의 예측 발행",
      detail: `모델 v${day.model}`,
      tone: day.kind === "fallback" ? "warning" : undefined,
    });
  }
  if (run.alerts.some((a) => a.date === day.date && a.message.includes("올라오지 않았습니다"))) {
    result.push({ time: "01:00", text: "늦어진 관측을 알림", tone: "warning" });
  }
  return result;
}

/** "다음 사건"으로 건너뛸 날짜. 이어지는 경보는 첫날만 센다. */
export function milestones(run: Run): number[] {
  const notified = new Set(run.alerts.map((a) => a.date));
  return run.days.flatMap((day, i) => {
    const started = run.incidents.some((x) => x.start === day.date);
    const first = notified.has(day.date) && !notified.has(run.days[i - 1]?.date ?? "");
    return started || first || day.upload === "rolled_back" || day.evaluation?.promoted ? [i] : [];
  });
}
