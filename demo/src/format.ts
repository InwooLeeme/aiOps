export const mwh = (value: number) => `${Math.round(value).toLocaleString("ko-KR")} MWh`;
export const shortDate = (date: string) => `${Number(date.slice(5, 7))}월 ${Number(date.slice(8))}일`;
export const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value));
