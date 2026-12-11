import { useState } from "react";
import { Check, LockKeyhole } from "lucide-react";

const HARD_RULES = [
  ["Voice Range", "Keeps every part within a safe singing range."],
  ["Voice Spacing", "Keeps nearby voices from spreading too far apart."],
  ["Chord Membership", "Blocks notes that do not fit the active harmony."],
];

function percentage(value) {
  return `${(Number(value || 0) * 100).toFixed(2)}%`;
}

function SolverGraph({ trace, selectedStep, onSelectStep }) {
  if (!trace.length) return <div className="small-note">Generate a passage to see the solver's beat-by-beat choices.</div>;
  const left = 36;
  const gap = 54;
  const top = 36;
  const nodeGap = 31;
  const width = Math.max(620, left * 2 + (trace.length - 1) * gap);
  const height = 220;
  const points = trace.map((beat, column) => {
    const nodes = beat.lattice_preview || [];
    const selected = Math.max(0, nodes.findIndex((node) => node.is_selected));
    return nodes.map((node, row) => ({
      ...node,
      x: left + column * gap,
      y: top + row * nodeGap,
      selected: row === selected && Boolean(node.is_selected),
      column,
      row,
    }));
  });
  const chosenPath = points.map((column) => column.find((node) => node.selected)).filter(Boolean);

  return (
    <div className="solver-graph-wrap">
      <svg
        aria-label="Viterbi beam-search options and optimal path"
        className="solver-graph"
        role="img"
        viewBox={`0 0 ${width} ${height}`}
      >
        {points.slice(0, -1).flatMap((column, index) => (
          column.flatMap((source, sourceIndex) => (
            points[index + 1].map((target, targetIndex) => (
              <line
                key={`${index}-${sourceIndex}-${targetIndex}`}
                stroke="var(--border-subtle)"
                strokeWidth="1"
                x1={source.x + 5}
                x2={target.x - 5}
                y1={source.y}
                y2={target.y}
              />
            ))
          ))
        ))}
        {chosenPath.length > 1 && (
          <polyline
            fill="none"
            points={chosenPath.map((node) => `${node.x},${node.y}`).join(" ")}
            stroke="var(--accent-primary)"
            strokeWidth="2"
          />
        )}
        {points.map((column, index) => {
          const relaxed = trace[index].soft_violations?.length > 0;
          return (
            <g
              aria-label={`Select beat ${index + 1}`}
              className="piano-beat"
              key={index}
              onClick={() => onSelectStep(index)}
              onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault();
                  onSelectStep(index);
                }
              }}
              role="button"
              tabIndex={0}
            >
              <rect
                fill="transparent"
                height={height - 20}
                width={gap}
                x={left + index * gap - gap / 2}
                y="20"
              />
              <text
                fill={selectedStep === index ? "var(--accent-primary)" : "var(--text-secondary)"}
                fontSize="8"
                textAnchor="middle"
                x={left + index * gap}
                y="15"
              >
                {index + 1}
              </text>
              {relaxed && (
                <circle
                  cx={left + index * gap}
                  cy={top - 11}
                  fill="none"
                  r="11"
                  stroke="var(--status-caution)"
                  strokeWidth="1.5"
                />
              )}
              {column.map((node, row) => (
                <g key={`${index}-${row}`}>
                  <circle
                    cx={node.x}
                    cy={node.y}
                    fill={node.is_hard_blocked ? "var(--status-error)" : node.selected ? "var(--accent-primary)" : "var(--bg-hover)"}
                    r={node.selected ? 6 : 4}
                    stroke={node.is_hard_blocked ? "var(--status-error)" : "var(--text-secondary)"}
                    strokeWidth="1"
                  />
                  {node.is_hard_blocked && (
                    <text fill="var(--bg-canvas)" fontSize="9" textAnchor="middle" x={node.x} y={node.y + 3}>×</text>
                  )}
                  {node.selected && (
                    <title>{`Beat ${index + 1}, selected candidate, NLL ${Number(node.nll || 0).toFixed(3)}`}</title>
                  )}
                </g>
              ))}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

function RuleDisclosure({ rule, active }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="rule-row">
      <button
        aria-expanded={open}
        className="rule-toggle"
        onClick={() => setOpen((value) => !value)}
        type="button"
      >
        <span className="rule-name">{rule.label || rule.rule}</span>
      </button>
      <span className={`rule-state ${active && rule.violated ? "caution" : ""}`}>
        {active && rule.violated ? "Adapted" : "Checked"}
      </span>
      <span className="rule-weight">
        {Number(rule.weight ?? rule.base_weight ?? 0).toFixed(1)} → {Number(rule.effective_weight ?? rule.applied_penalty ?? rule.weight ?? 0).toFixed(2)}
      </span>
      {open && (
        <div className="small-note" style={{ flexBasis: "100%" }}>
          {rule.plain_meaning || "A minor style preference checked by the solver."}
        </div>
      )}
    </div>
  );
}

export default function DpInspector({
  result,
  benchmarks,
  selectedStep = 0,
  onSelectStep,
}) {
  const trace = result?.trace || [];
  const index = Math.max(0, Math.min(trace.length - 1, selectedStep));
  const beat = trace[index];
  const summary = result?.summary || {};
  const humanRate = benchmarks?.ablation_summary?.human_reference?.soft_violation_rate ?? 0.0662;
  const blocked = Number(beat?.hard_guardrails?.blocked_candidates || 0);

  return (
    <div className="canvas-panel">
      <div className="kpi-grid">
        <div className="kpi-card success">
          <span className="kpi-label">Safety Errors</span>
          <span className="kpi-value">0%</span>
          <span className="kpi-note">Always Locked</span>
        </div>
        <div className="kpi-card primary">
          <span className="kpi-label">Style Liberties</span>
          <span className="kpi-value">{percentage(summary.soft_violation_rate)}</span>
          <span className="kpi-note">Target &lt; 6.6%</span>
        </div>
        <div className="kpi-card caution">
          <span className="kpi-label">Human Bach Avg</span>
          <span className="kpi-value">{percentage(humanRate)}</span>
          <span className="kpi-note">Real Chorales</span>
        </div>
        <div className="kpi-card secondary">
          <span className="kpi-label">Solver Speed</span>
          <span className="kpi-value">{Number(summary.runtime_ms || 0).toFixed(0)}<small> ms</small></span>
          <span className="kpi-note">Time to generate</span>
        </div>
      </div>

      <section className="canvas-panel">
        <div className="panel-heading">
          <h3>Viterbi Beam-Search Graph</h3>
          <p>Blue path: chosen notes · Red: unsafe option pruned · Amber: rule adapted</p>
        </div>
        <div className="visual-panel">
          <SolverGraph onSelectStep={onSelectStep} selectedStep={index} trace={trace} />
        </div>
      </section>

      <section className="canvas-panel">
        <div className="panel-heading">
          <h3>Guardrail Inspector · Beat {trace.length ? index + 1 : "—"}</h3>
          <p>{blocked} unsafe candidates blocked on this beat</p>
        </div>
        <div className="guardrail-groups">
          <div className="guardrail-group">
            <h4>Core Safety Rules (Never Broken)</h4>
            <div className="rule-list">
              {HARD_RULES.map(([name, description]) => (
                <div className="rule-row" key={name} title={description}>
                  <span className="rule-name">{name}</span>
                  <span className="rule-state"><LockKeyhole size={11} /> Locked</span>
                </div>
              ))}
              <div className="rule-row">
                <span className="rule-name">Invalid chords blocked</span>
                <span className="rule-state"><Check size={11} /> {blocked}</span>
              </div>
            </div>
          </div>
          <div className="guardrail-group">
            <h4>Minor Style Rules (Adapt to Confidence)</h4>
            {beat?.rule_details?.length ? (
              <div className="rule-list">
                {beat.rule_details.map((rule) => (
                  <RuleDisclosure active={Boolean(beat.soft_violations?.length)} key={rule.rule} rule={rule} />
                ))}
              </div>
            ) : (
              <div className="small-note">Select a beat to inspect the minor style rules checked here.</div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
