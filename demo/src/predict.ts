import type { Model, ModelInput } from "./types.ts";

/** serving_app/fallback.py의 features와 같은 식. */
function features(input: ModelInput): number[] {
  const [year, month, day] = input.date.split("-").map(Number);
  const dayOfYear = (Date.UTC(year, month - 1, day) - Date.UTC(year, 0, 1)) / 86_400_000;
  const phase = (2 * Math.PI * dayOfYear) / 365.25;
  const [s, c] = [Math.sin(phase), Math.cos(phase)];
  const { temperature: t, humidity: h, wind_speed: w, cloud_cover: k, radiation: r } = input;
  return [t, h, w, k, r, s, c, r * s, r * c, r * k, k ** 2, r ** 2, r * t, h * r];
}

/** 그날의 총발전량(MWh). 설비 이용률 × 설비용량 × 24시간 × 최근 발전 수준. */
export function predict(model: Model, input: ModelInput): number {
  const values = features(input);
  const bias = model.weights[values.length];
  const capacityFactor = values.reduce(
    (sum, value, i) => sum + ((value - model.center[i]) / model.scale[i]) * model.weights[i],
    bias,
  );
  return Math.max(0, capacityFactor) * input.capacity * model.capacityFactor * 24 * input.level;
}
