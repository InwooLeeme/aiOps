import { useEffect, useMemo, useState } from "react";

import { DetailChart, YearStrip } from "./charts.tsx";
import incidents from "./data/incidents.json";
import normal from "./data/normal.json";
import rollback from "./data/rollback.json";
import { milestones, steps } from "./events.ts";
import { Forecast } from "./Forecast.tsx";
import { mwh, shortDate } from "./format.ts";
import type { Run } from "./types.ts";

const SCENARIOS = {
  normal: {
    label: "평상시",
    run: normal as Run,
    start: 120,
    note: "2025년의 실제 발전량을 그대로 흘린 기록입니다. 흐려서 발전량이 적은 날은 틀린 양이 비슷해도 오차율이 크게 나옵니다.",
  },
  incidents: {
    label: "일부러 낸 장애 8가지",
    run: incidents as Run,
    start: 120,
    note: "시스템의 대응을 보려고 일부러 고장을 낸 기록입니다. 회색 구간이 고장 기간이며, 이때의 큰 오차는 평소 성능이 아닙니다. 출력 제한 기간의 발전량은 합성한 값입니다.",
  },
  rollback: {
    label: "모델 교체와 되돌리기",
    run: rollback as Run,
    start: 18,
    note: "1월 19일에 교체한 모델이 이전 모델보다 나빠 2월 7일에 자동으로 되돌린 기록입니다. 풍속을 쓰던 이전 버전 모델의 결과입니다.",
  },
} as const;
type Key = keyof typeof SCENARIOS;

const COLUMNS = ["문제", "해결", "측정", "전", "후"];
const FIXES = [
  ["끝내 오지 않는 관측 때문에 같은 알림을 매일 보냄", "새로 늦어진 날과 7일 뒤에만 알림", "장애 상황에서 알림을 받은 날", "112일", "36일"],
  ["자동 재학습이 오히려 오차를 늘림", "교체 기준을 높이고, 이전 모델보다 나쁘면 자동으로 되돌림", "평상시 RMSE", "275 MWh", "270 MWh"],
  ["공개 자료에 풍속이 없어 거의 매일 예비 방식으로 예측", "풍속이 필요 없는 모델로 변경", "예비 방식으로 발행한 날", "364일", "0일"],
];

export function App() {
  const [key, setKey] = useState<Key>("normal");
  const [index, setIndex] = useState<number>(SCENARIOS.normal.start);
  const [playing, setPlaying] = useState(false);
  const { run, note } = SCENARIOS[key];
  const stops = useMemo(() => milestones(run), [run]);
  const day = run.days[index];
  const active = run.incidents.filter((x) => x.start <= day.date && day.date <= x.end);
  const last = run.days.length - 1;

  useEffect(() => {
    if (!playing) return;
    if (index >= last) {
      setPlaying(false);
      return;
    }
    const timer = setTimeout(() => setIndex(index + 1), 250);
    return () => clearTimeout(timer);
  }, [playing, index, last]);

  const select = (next: number) => {
    setPlaying(false);
    setIndex(next);
  };
  const choose = (next: Key) => {
    setPlaying(false);
    setKey(next);
    setIndex(SCENARIOS[next].start);
  };
  const play = () => {
    if (!playing && index === last) setIndex(0);
    setPlaying(!playing);
  };
  const next = stops.find((i) => i > index);
  const { summary } = run;

  return (
    <main>
      <header>
        <h1>제주 태양광 발전량 예측 서비스를 1년치 자료로 돌려 보았습니다</h1>
        <p className="lead">
          2025년 365일을 실제 서버에 하루씩 흘려 예측, 성능 감시, 재학습을 재현했습니다. <b>저장된 재생 기록이며 실시간 운영이 아닙니다.</b>
        </p>
        <a href="https://github.com/InwooLeeme/aiOps">GitHub에서 코드 보기</a>
      </header>

      <section aria-labelledby="replay-title">
        <h2 id="replay-title">1년 재생</h2>
        <div className="scenarios" role="group" aria-label="재생할 상황">
          {(Object.keys(SCENARIOS) as Key[]).map((name) => (
            <button key={name} type="button" aria-pressed={name === key} onClick={() => choose(name)}>
              {SCENARIOS[name].label}
            </button>
          ))}
        </div>
        <p className="note">{note}</p>
        <dl className="summary">
          <div>
            <dt>예측을 발행한 날</dt>
            <dd>{summary.issued} / 365일</dd>
          </div>
          <div>
            <dt>예측 오차율</dt>
            <dd>{summary.wape.toFixed(1)}%</dd>
          </div>
          <div>
            <dt>전날 값을 그대로 썼다면</dt>
            <dd>{summary.persistenceWape.toFixed(1)}%</dd>
          </div>
          <div>
            <dt>알림을 받은 날</dt>
            <dd>{summary.alertDays}일</dd>
          </div>
        </dl>

        <p className="note">
          오차율은 틀린 양의 합을 실제 발전량의 합으로 나눈 값(WAPE)입니다. RMSE는 {mwh(summary.rmse)}입니다.
        </p>

        <YearStrip run={run} index={index} onSelect={select} />
        <div className="legend">
          <span className="box actual-box">실제 발전량</span>
          <span className="line-key">예측</span>
          <span className="box warning-box">경보 또는 예비 발행</span>
          <span className="box critical-box">미발행 또는 되돌리기</span>
        </div>

        <div className="controls">
          <button type="button" className="primary" onClick={play}>
            {playing ? "멈추기" : "재생"}
          </button>
          <button type="button" disabled={index === 0} onClick={() => select(index - 1)}>
            전날
          </button>
          <button type="button" disabled={index === last} onClick={() => select(index + 1)}>
            다음 날
          </button>
          <button type="button" disabled={next === undefined} onClick={() => select(next!)}>
            다음 사건으로
          </button>
        </div>

        <div className="day">
          <div>
            <p className="unit">하루 총발전량 (MWh)</p>
            <DetailChart run={run} index={index} onSelect={select} />
          </div>
          <div className="log" aria-live={playing ? "off" : "polite"}>
            <h3>{shortDate(day.date)}</h3>
            {active.map((x) => (
              <p key={x.name} className="active">
                <b>일부러 낸 장애</b> {x.description}
              </p>
            ))}
            <ol>
              {steps(run, day).map((step, i) => (
                <li key={i} className={step.tone}>
                  <time>{step.time}</time>
                  <div>
                    {step.text}
                    {step.detail && <small>{step.detail}</small>}
                  </div>
                </li>
              ))}
            </ol>
            <dl className="values">
              <div>
                <dt>예측</dt>
                <dd>{day.predicted === undefined ? "없음" : mwh(day.predicted)}</dd>
              </div>
              <div>
                <dt>실제</dt>
                <dd>{day.actual === undefined ? "관측 없음" : mwh(day.actual)}</dd>
              </div>
            </dl>
          </div>
        </div>
      </section>

      <Forecast key={index} index={index} recorded={day.predicted} />

      <section aria-labelledby="fixes-title">
        <h2 id="fixes-title">재생하며 찾아 고친 문제</h2>
        <p className="lead">기능 테스트는 모두 통과했지만 1년을 돌려 보고서야 드러난 문제입니다.</p>
        <div className="table">
          <table>
            <thead>
              <tr>
                {COLUMNS.map((name) => (
                  <th key={name}>{name}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {FIXES.map((row) => (
                <tr key={row[0]}>
                  {row.map((cell, i) => (
                    <td key={i} data-label={COLUMNS[i]}>{cell}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="note">
          재학습은 손해를 막은 것이며 2025년에 재학습으로 얻은 이득은 없습니다. 2025년의 문제를 보고 고쳤으므로 완전히 독립적인
          평가도 아닙니다.
        </p>
      </section>

      <footer>
        발전량: 한국동서발전 제주 기상관측 및 태양광 발전 현황. 예보:{" "}
        <a href="https://open-meteo.com/">Weather data by Open-Meteo.com</a> (CC BY 4.0), 6개 지점 평균으로 가공.
      </footer>
    </main>
  );
}
