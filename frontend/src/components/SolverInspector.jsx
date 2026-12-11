function percent(value) {
  return value == null ? "—" : `${(Number(value) * 100).toFixed(2)}%`;
}

const SAFETY_RULE_NAMES = {
  voice_range: "Notes stay in a safe range",
  voice_crossing: "Harmony parts do not cross",
  chord_membership: "Notes fit the allowed harmony",
};

function LatticeGraph({ trace, selectedStep, onSelectStep }) {
  if (!trace.length) return <div className="empty-state">Create a result to see how the solver checks its choices.</div>;
  const columnGap = 92;
  const top = 40;
  const nodeGap = 54;
  const left = 44;
  const width = Math.max(680, left * 2 + trace.length * columnGap);
  const height = 350;
  const nodePoint = (column, row) => ({
    x: left + column * columnGap,
    y: top + row * nodeGap,
  });
  const positions = trace.map((item, index) => {
    const nodes = item.lattice_preview || [];
    const selected = Math.max(0, nodes.findIndex((node) => node.is_selected));
    return nodes.map((node, row) => ({ node, ...nodePoint(index, row), selected: row === selected && node.is_selected }));
  });
  const path = positions
    .map((nodes) => nodes.find((node) => node.selected))
    .filter(Boolean)
    .map((node) => `${node.x},${node.y}`);

  return (
    <div className="lattice-wrap">
      <svg
        aria-label="Solver choices across beats"
        className="lattice-svg"
        height={height}
        role="img"
        viewBox={`0 0 ${width} ${height}`}
        width={width}
      >
        {positions.slice(0, -1).flatMap((nodes, index) =>
          nodes.flatMap((source, sourceIndex) =>
            positions[index + 1].map((target, targetIndex) => (
              <line
                className="lattice-edge"
                key={`${index}-${sourceIndex}-${targetIndex}`}
                x1={source.x + 8}
                x2={target.x - 8}
                y1={source.y}
                y2={target.y}
              />
            )),
          ),
        )}
        {path.length > 1 && <polyline className="lattice-path" points={path.join(" ")} />}
        {positions.map((nodes, column) => (
          <g key={column} onClick={() => onSelectStep(column)} role="button" tabIndex={0}>
            <text className="svg-label" textAnchor="middle" x={nodePoint(column, 0).x} y="17">Beat {column + 1}</text>
            <rect
              fill="transparent"
              height={height - 24}
              width={columnGap - 8}
              x={nodePoint(column, 0).x - 30}
              y="23"
            />
            {nodes.map(({ node, x, y, selected }, row) => (
              <g key={`${column}-${row}`}>
                <circle
                  className={[
                    "lattice-node",
                    selected ? "selected" : "",
                    node.is_hard_blocked ? "blocked" : "",
                    trace[column].soft_violations?.length ? "relaxed" : "",
                  ].join(" ")}
                  cx={x}
                  cy={y}
                  onClick={() => onSelectStep(column)}
                  r={selected ? 9 : 6}
                >
                  <title>
                    {`Beat ${column + 1}: option score ${Number(node.nll).toFixed(3)}, ${node.is_hard_blocked ? "blocked by a safety check" : "available"}. Lower scores mean the AI preferred this option.`}
                  </title>
                </circle>
                {node.is_hard_blocked && (
                  <text className="blocked-mark" fontSize="13" textAnchor="middle" x={x} y={y + 4}>×</text>
                )}
              </g>
            ))}
          </g>
        ))}
        <text className="svg-label" x="16" y={height - 10}>Each column shows options the solver checked. The blue line follows the option chosen for each beat.</text>
      </svg>
    </div>
  );
}

export default function SolverInspector({
  result,
  selectedStep,
  onSelectStep,
  onAsk,
  benchmarks,
}) {
  const trace = result?.trace || [];
  const index = Math.max(0, Math.min(trace.length - 1, selectedStep));
  const item = trace[index];
  const summary = result?.summary || {};
  const humanRate = benchmarks?.ablation_summary?.human_reference?.soft_violation_rate;
  const rules = item?.rule_details || [];
  const adaptiveTau = Number(
    result?.adaptive_tau
      ?? benchmarks?.ablation_summary?.calibration?.adaptive_tau
      ?? 0.6455,
  );
  const question = async () => {
    if (!item) return;
    await onAsk(`Why did Beat ${index + 1} change?`);
  };

  return (
    <div className="view-wrap inspector-grid">
      <aside className="explain-pane">
        <section className="card">
          <div className="section-heading">
            <h2>Beat details</h2>
            <span className="beat-badge">{item ? `BEAT ${index + 1}` : "NO TRACE"}</span>
          </div>
          {item ? (
            <>
              <p className="selected-explanation">{item.explanation}</p>
              <div className="guardrail-list">
                <div className="guardrail-row"><span>AI uncertainty</span><span className="mono">{(Number(item.uncertainty) * 100).toFixed(0)}%</span></div>
                <div className="guardrail-row"><span>Caution limit</span><span className="mono">{(adaptiveTau * 100).toFixed(0)}%</span></div>
                <div className="guardrail-row"><span>Unsafe options blocked</span><span className="mono">{Number(item.hard_guardrails?.blocked_candidates || 0)}</span></div>
              </div>
              <button className="button-secondary" onClick={question} type="button">Ask why this beat changed</button>
            </>
          ) : (
            <div className="empty-state">Select a beat to see why the AI chose these notes.</div>
          )}
        </section>
        <section className="card">
          <div className="section-heading">
            <h3>{result?.mode === "adaptive" ? "Minor Style Rules (Adapt to Confidence)" : "Minor Style Rules"}</h3>
          </div>
          {rules.length ? (
            <div className="rule-list">
              {rules.map((rule) => (
                <div className="rule-row" key={rule.rule}>
                  <span title={rule.plain_meaning}>{rule.label}</span>
                  <span className="mono" title="Style-rule strength">{Number.isFinite(Number(rule.effective_weight)) ? Number(rule.effective_weight).toFixed(2) : "Full"}</span>
                </div>
              ))}
            </div>
          ) : <div className="small status-success">All minor style rules passed on this beat.</div>}
        </section>
      </aside>

      <main className="inspector-main">
        <div className="kpi-grid">
          <section className="card kpi-card">
            <div className="eyebrow">Safety errors</div>
            <div className="metric-value status-success">0%</div>
            <div className="metric-caption">Always locked · {summary.total_hard_blocked || 0} unsafe options blocked</div>
          </section>
          <section className="card kpi-card">
            <div className="eyebrow">Style liberties</div>
            <div className="metric-value">{percent(summary.soft_violation_rate)}</div>
            <div className="metric-caption">Target under 6.6%</div>
          </section>
          <section className="card kpi-card">
            <div className="eyebrow">Human Bach average</div>
            <div className="metric-value status-warning">{percent(humanRate ?? 0.0662152)}</div>
            <div className="metric-caption">Measured on real Bach examples</div>
          </section>
          <section className="card kpi-card">
            <div className="eyebrow">Solver speed</div>
            <div className="metric-value">{Number(summary.runtime_ms || 0).toFixed(1)}<span className="small"> ms</span></div>
            <div className="metric-caption">Time to create this result</div>
          </section>
        </div>

        <div className="inspector-bottom">
          <section className="card">
            <div className="section-heading">
              <h2>How the solver checks choices</h2>
              <span className="eyebrow">Comparing options beat by beat</span>
            </div>
            {trace.length ? (
              <LatticeGraph trace={trace} selectedStep={index} onSelectStep={onSelectStep} />
            ) : <div className="empty-state">Create a result to see the solver’s choices.</div>}
          </section>
          <section className="card">
            <div className="section-heading"><h2>Core Safety Rules (Never Broken)</h2></div>
            {item ? (
              <>
                <div className="guardrail-list">
                  {["voice_range", "voice_crossing", "chord_membership"].map((rule) => (
                    <div className="guardrail-row" key={rule}>
                      <span>{SAFETY_RULE_NAMES[rule]}</span>
                      <span className="guardrail-state">✓ Always on</span>
                    </div>
                  ))}
                  <div className="guardrail-row">
                    <span>Unsafe options blocked</span>
                    <span className="mono">{item.hard_guardrails.blocked_candidates}</span>
                  </div>
                </div>
                <div className="small muted" style={{ marginTop: 12 }}>
                  Notes chosen: {Object.values(item.note_names).join(" · ")}
                </div>
              </>
            ) : <div className="empty-state">Select a beat to see which safety checks stayed on.</div>}
          </section>
        </div>
      </main>
    </div>
  );
}
