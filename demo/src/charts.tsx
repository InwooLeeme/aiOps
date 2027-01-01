import { useEffect, useRef, useState } from "react";

import { clamp, mwh, shortDate } from "./format.ts";
import type { Day, Run } from "./types.ts";

const MAX = 3000;

function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(960);
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    observer.observe(ref.current!);
    return () => observer.disconnect();
  }, []);
  return [ref, width] as const;
}

const problem = (day: Day) =>
  day.predicted === undefined || day.upload === "rolled_back"
    ? "critical"
    : day.evaluation?.degraded || day.kind === "fallback"
      ? "warning"
      : null;

/** 1년 전체. 막대 위를 끌어 날짜를 고른다. */
export function YearStrip({ run, index, onSelect }: { run: Run; index: number; onSelect: (i: number) => void }) {
  const [ref, width] = useWidth();
  const height = 76;
  const step = width / run.days.length;
  const at = (date: string) => run.days.findIndex((d) => d.date === date);
  return (
    <div className="strip" ref={ref}>
      <svg width={width} height={height + 40} aria-hidden="true">
        {run.incidents
          .filter((x) => x.name !== "crash_in_training")
          .map((x) => {
            const start = at(x.start) * step;
            const end = (at(x.end) + 1) * step;
            return (
              <rect key={x.name} className="incident" x={start} y={0} width={Math.max(3, end - start)} height={height} />
            );
          })}
        {run.days.map((day, i) => {
          const h = ((day.actual ?? 0) / MAX) * (height - 4);
          return <rect key={day.date} className="actual" x={i * step} y={height - h} width={Math.max(0.6, step - 0.5)} height={h} />;
        })}
        {run.days.map((day, i) => {
          const tone = problem(day);
          return tone && <rect key={day.date} className={tone} x={i * step} y={height + 5} width={Math.max(1.5, step)} height={8} />;
        })}
        {run.days.map((day, i) =>
          day.date.endsWith("-01") && (width > 560 || Number(day.date.slice(5, 7)) % 2) ? (
            <text key={day.date} className="tick" x={i * step} y={height + 34}>
              {Number(day.date.slice(5, 7))}월
            </text>
          ) : null,
        )}
        <rect className="cursor" x={clamp(index * step - 1, 0, width - 3)} y={0} width={3} height={height + 16} />
      </svg>
      <input
        type="range"
        min={0}
        max={run.days.length - 1}
        value={index}
        aria-label="날짜 선택"
        aria-valuetext={shortDate(run.days[index].date)}
        onChange={(e) => onSelect(Number(e.target.value))}
      />
    </div>
  );
}

/** 고른 날 앞뒤의 예측과 실제 발전량. */
export function DetailChart({ run, index, onSelect }: { run: Run; index: number; onSelect: (i: number) => void }) {
  const [ref, width] = useWidth();
  const [hover, setHover] = useState<number | null>(null);
  const count = width < 560 ? 15 : 31;
  const first = clamp(index - Math.floor(count / 2), 0, run.days.length - count);
  const days = run.days.slice(first, first + count);
  const [left, top, height] = [44, 10, 220];
  const step = (width - left) / count;
  const x = (i: number) => left + (i + 0.5) * step;
  const y = (value: number) => top + height - (value / MAX) * height;
  const bar = Math.min(24, step - 3);
  const lines: string[] = [];
  let open = false;
  days.forEach((day, i) => {
    if (day.predicted === undefined) {
      open = false;
      return;
    }
    lines.push(`${open ? "L" : "M"}${x(i)},${y(day.predicted)}`);
    open = true;
  });
  const shown = hover ?? index - first;
  const day = days[shown];
  const pick = (clientX: number, box: DOMRect) =>
    clamp(Math.floor((clientX - box.left - left) / step), 0, count - 1);
  return (
    <div className="detail" ref={ref}>
      <svg
        width={width}
        height={top + height + 30}
        role="img"
        aria-label={`${shortDate(days[0].date)}부터 ${shortDate(days[count - 1].date)}까지의 예측과 실제 발전량`}
        onPointerMove={(e) => setHover(pick(e.clientX, e.currentTarget.getBoundingClientRect()))}
        onPointerLeave={() => setHover(null)}
        onClick={(e) => onSelect(first + pick(e.clientX, e.currentTarget.getBoundingClientRect()))}
      >
        {[0, 1000, 2000, 3000].map((value) => (
          <g key={value}>
            <line className="grid" x1={left} x2={width} y1={y(value)} y2={y(value)} />
            <text className="tick" x={left - 8} y={y(value) + 4} textAnchor="end">
              {value.toLocaleString("ko-KR")}
            </text>
          </g>
        ))}
        <rect className="selected" x={x(index - first) - step / 2} y={top} width={step} height={height} />
        {days.map((d, i) =>
          d.actual === undefined ? null : (
            <path key={d.date} className="actual" d={column(x(i) - bar / 2, y(d.actual), bar, top + height)} />
          ),
        )}
        <path className="predicted" d={lines.join("")} />
        {days.map((d, i) =>
          d.predicted === undefined ? (
            <text key={d.date} className="missed" x={x(i)} y={top + 14} textAnchor="middle">
              미발행
            </text>
          ) : (
            <circle key={d.date} className="point" cx={x(i)} cy={y(d.predicted)} r={4} />
          ),
        )}
        {days.map((d, i) =>
          i % (count > 20 ? 5 : 3) === 1 ? (
            <text key={d.date} className="tick" x={x(i)} y={top + height + 20} textAnchor="middle">
              {`${Number(d.date.slice(5, 7))}/${Number(d.date.slice(8))}`}
            </text>
          ) : null,
        )}
        {hover !== null && <line className="crosshair" x1={x(hover)} x2={x(hover)} y1={top} y2={top + height} />}
      </svg>
      {hover !== null && (
        <div className="tooltip" style={{ left: clamp(x(shown), 90, width - 90) }}>
          <strong>{shortDate(day.date)}</strong>
          <span className="key key-actual">실제 {day.actual === undefined ? "관측 없음" : mwh(day.actual)}</span>
          <span className="key key-predicted">예측 {day.predicted === undefined ? "미발행" : mwh(day.predicted)}</span>
        </div>
      )}
    </div>
  );
}

/** 위쪽만 둥근 막대. */
function column(x: number, y: number, width: number, base: number): string {
  const r = Math.min(4, width / 2, base - y);
  return `M${x},${base}V${y + r}Q${x},${y} ${x + r},${y}H${x + width - r}Q${x + width},${y} ${x + width},${y + r}V${base}Z`;
}
