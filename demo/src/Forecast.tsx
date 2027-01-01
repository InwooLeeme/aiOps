import { useState } from "react";

import modelData from "./data/model.json";
import { mwh, shortDate } from "./format.ts";
import { predict } from "./predict.ts";
import type { Model, Weather } from "./types.ts";

const model = modelData as Model;
const FIELDS: { key: keyof Weather; label: string; unit: string; step: number }[] = [
  { key: "radiation", label: "하루 일사량", unit: "MJ/m²", step: 0.1 },
  { key: "cloud_cover", label: "구름의 양", unit: "/ 10", step: 0.1 },
  { key: "temperature", label: "평균 기온", unit: "℃", step: 0.1 },
  { key: "humidity", label: "평균 습도", unit: "%", step: 0.5 },
  { key: "wind_speed", label: "평균 풍속", unit: "m/s", step: 0.1 },
];
// 2025년에 실제로 있었던 범위 안에서만 바꿀 수 있게 한다.
const RANGE = Object.fromEntries(
  FIELDS.map(({ key }) => {
    const values = model.inputs.map((input) => input[key]);
    return [key, [Math.floor(Math.min(...values)), Math.ceil(Math.max(...values))]];
  }),
);

export function Forecast({ index, recorded }: { index: number; recorded?: number }) {
  const original = model.inputs[index];
  const [input, setInput] = useState(original);
  const before = predict(model, original);
  const after = predict(model, input);
  const difference = after - before;
  const changed = FIELDS.some(({ key }) => input[key] !== original[key]);
  return (
    <section aria-labelledby="forecast-title">
      <h2 id="forecast-title">날씨를 바꾸면 예측은 어떻게 달라질까</h2>
      <p className="lead">
        {shortDate(original.date)}의 하루 전 예보에서 시작합니다. 값을 바꾸면 서비스와 같은 식으로 브라우저에서 다시 계산합니다.
      </p>
      <div className="forecast">
        <div className="sliders">
          {FIELDS.map(({ key, label, unit, step }) => (
            <div key={key}>
              <label htmlFor={key}>{label}</label>
              <output htmlFor={key}>
                {input[key].toFixed(1)} {unit}
              </output>
              <input
                id={key}
                type="range"
                min={RANGE[key][0]}
                max={RANGE[key][1]}
                step={step}
                value={input[key]}
                onChange={(e) => setInput({ ...input, [key]: Number(e.target.value) })}
              />
            </div>
          ))}
        </div>
        <div className="answer" aria-live="polite">
          <span>예상 발전량</span>
          <strong>{mwh(after)}</strong>
          <p>
            {changed
              ? `원래 예보의 ${mwh(before)}보다 ${mwh(Math.abs(difference))} ${difference >= 0 ? "많음" : "적음"}`
              : "원래 예보로 계산한 값"}
          </p>
          {recorded !== undefined && Math.abs(recorded - before) >= 1 && (
            <p>
              위 기록의 예측({mwh(recorded)})과 다릅니다. 기록은 그때의 모델과 입력으로, 여기서는 지금 모델과 평상시 입력으로
              계산합니다.
            </p>
          )}
          <button type="button" disabled={!changed} onClick={() => setInput(original)}>
            원래 예보로 되돌리기
          </button>
          <small>
            설비용량 {Math.round(input.capacity)} MW와 최근 발전 수준은 그날의 값으로 고정합니다. 실제로 함께 나타나기 어려운
            날씨를 고르면 예측도 믿기 어렵습니다.
          </small>
        </div>
      </div>
    </section>
  );
}
