import { useEffect, useRef } from "react";
import {
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

function ChartTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="chart-tooltip">
      <strong>Beat {label}</strong>
      {payload.map((entry) => (
        <p key={entry.dataKey} style={{ color: entry.color }}>
          {entry.name}: {Number(entry.value).toFixed(0)}%
        </p>
      ))}
    </div>
  );
}

function BeatMarker({ cx, cy, payload }) {
  const color = payload.quadrant === "expressive_liberty"
    ? "var(--status-caution)"
    : ["rule_slip", "critical_error"].includes(payload.quadrant)
      ? "var(--status-error)"
      : null;
  if (!color || !Number.isFinite(cx) || !Number.isFinite(cy)) return null;
  return <circle cx={cx} cy={cy} fill={color} r="3.5" stroke="var(--bg-canvas)" strokeWidth="1.5" />;
}

export default function UncertaintyChart({
  trace = [],
  auditCards = [],
  tau = 0.6455,
  selectedStep = 0,
  onSelectStep,
}) {
  const chartScrollRef = useRef(null);
  const longScore = trace.length > 24;
  useEffect(() => {
    const scrollElement = chartScrollRef.current;
    if (!scrollElement || !longScore) return;
    const target = Math.max(0, selectedStep * 42);
    const left = Math.max(0, target - scrollElement.clientWidth / 2);
    scrollElement.scrollTo({ left, behavior: "smooth" });
  }, [longScore, selectedStep]);
  const quadrants = new Map(auditCards.map((card) => [Number(card.step), card.quadrant]));
  const data = trace.map((beat, index) => {
    const rawStrictness = Number(beat.active_scale ?? 1);
    return {
      beat: index + 1,
      uncertainty: Number(beat.uncertainty || 0) * 100,
      strictness: Number.isFinite(rawStrictness)
        ? Math.max(0, Math.min(1, rawStrictness)) * 100
        : 100,
      quadrant: quadrants.get(index),
    };
  });
  const selectFromChart = (state) => {
    if (Number.isInteger(state?.activeTooltipIndex)) {
      onSelectStep?.(state.activeTooltipIndex);
    }
  };

  if (!data.length) {
    return <div className="small-note">AI confidence and rule strictness appear here after generation.</div>;
  }

  return (
    <div className={`chart-wrap ${longScore ? "long-score" : ""}`} ref={chartScrollRef}>
      <div className="chart-inner" style={longScore ? { width: `${Math.max(800, data.length * 42)}px` } : undefined}>
        <ResponsiveContainer height="100%" width="100%">
          <ComposedChart data={data} margin={{ top: 8, right: 18, bottom: 3, left: 0 }} onClick={selectFromChart}>
          <CartesianGrid stroke="var(--border-subtle)" strokeDasharray="2 4" vertical={false} />
          <XAxis
            axisLine={{ stroke: "var(--border-subtle)" }}
            dataKey="beat"
            tick={{ fill: "var(--text-secondary)", fontSize: 9 }}
            tickLine={false}
            tickFormatter={(value) => `Beat ${value}`}
            interval={Math.max(0, Math.ceil(data.length / 8) - 1)}
          />
          <YAxis
            axisLine={false}
            domain={[0, 100]}
            tick={{ fill: "var(--text-secondary)", fontSize: 9 }}
            tickFormatter={(value) => `${value}%`}
            tickLine={false}
            ticks={[0, 25, 50, 75, 100]}
            width={40}
          />
          <Tooltip content={<ChartTooltip />} cursor={{ stroke: "var(--border-subtle)" }} />
          <ReferenceLine
            label={{ value: "Caution Limit", fill: "var(--text-secondary)", fontSize: 9, position: "insideTopRight" }}
            stroke="var(--accent-primary)"
            strokeDasharray="4 4"
            y={tau * 100}
          />
          <ReferenceLine
            stroke="transparent"
            x={selectedStep + 1}
          />
          <Line
            activeDot={{ r: 4, stroke: "var(--bg-canvas)", strokeWidth: 1 }}
            dataKey="uncertainty"
            dot={<BeatMarker />}
            name="AI Uncertainty"
            stroke="var(--accent-secondary)"
            strokeWidth={2}
            type="monotone"
          />
          <Line
            activeDot={{ r: 4, stroke: "var(--bg-canvas)", strokeWidth: 1 }}
            dataKey="strictness"
            dot={<BeatMarker />}
            name="Rule Strictness"
            stroke="var(--status-caution)"
            strokeWidth={2}
            type="monotone"
          />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
