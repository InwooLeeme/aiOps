import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { milestones, steps } from "../src/events.ts";
import { predict } from "../src/predict.ts";
import type { Model, Run } from "../src/types.ts";

const read = (name: string) =>
  JSON.parse(readFileSync(new URL(`../src/data/${name}.json`, import.meta.url), "utf8"));
const model: Model = read("model");
const runs: Record<string, Run> = {
  normal: read("normal"),
  incidents: read("incidents"),
  rollback: read("rollback"),
};

test("브라우저 계산이 365일의 서버 예측과 같다", () => {
  assert.equal(model.inputs.length, 365);
  model.inputs.forEach((input, i) => {
    const day = runs.normal.days[i];
    assert.equal(input.date, day.date);
    assert.ok(Math.abs(predict(model, input) - day.predicted!) < 0.001, input.date);
  });
});

test("요약의 오차가 날짜별 기록과 맞는다", () => {
  for (const run of Object.values(runs)) {
    const known = run.days.filter((d) => d.predicted !== undefined && d.actual !== undefined);
    const squared = known.map((d) => (d.predicted! - d.actual!) ** 2);
    const rmse = Math.sqrt(squared.reduce((a, b) => a + b, 0) / known.length);
    assert.equal(known.length, run.summary.scored);
    assert.ok(Math.abs(rmse - run.summary.rmse) < 1e-6);
  }
});

test("중요한 날의 기록을 풀어 쓴다", () => {
  const text = (run: Run, date: string) =>
    steps(run, run.days.find((d) => d.date === date)!).map((s) => `${s.text} ${s.detail ?? ""}`).join("\n");
  assert.match(text(runs.rollback, "2025-01-19"), /재학습한 모델로 교체/);
  assert.match(text(runs.rollback, "2025-02-07"), /되돌림 .*190\.9 MWh/);
  assert.match(text(runs.incidents, "2025-03-20"), /발행하지 못함/);
  assert.match(text(runs.incidents, "2025-04-10"), /3건을 거부/);
  assert.match(text(runs.incidents, "2025-02-10"), /예비 방식/);
});

test("모든 장애의 시작일로 건너뛸 수 있다", () => {
  const dates = milestones(runs.incidents).map((i) => runs.incidents.days[i].date);
  for (const incident of runs.incidents.incidents) assert.ok(dates.includes(incident.start));
});
