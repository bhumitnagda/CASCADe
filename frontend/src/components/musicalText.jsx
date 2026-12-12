import { Fragment } from "react";

const TOKEN = /(M\d+·B\d+(?:\.\d+)?|\b[A-G][#b]?-?\d\b)/g;

/** Render prose with inline pitch pills (E5) and location pills (M73·B3). */
export function MusicalText({ text }) {
  if (!text) return null;
  return text.split(TOKEN).map((part, index) => {
    if (index % 2 === 0) return <Fragment key={index}>{part}</Fragment>;
    const isLocation = part.startsWith("M");
    return (
      <span className={isLocation ? "loc-pill" : "pitch-pill"} key={index}>{part}</span>
    );
  });
}

export function PitchChange({ from, to }) {
  return (
    <span className="pitch-change">
      <span className="pitch-pill">{from}</span>
      <span aria-hidden="true" className="pitch-arrow">→</span>
      <span className="pitch-pill proposed">{to}</span>
    </span>
  );
}

/** Voice-change pills and Roman numeral tag for a verified MusicalExplanation. */
export function ExplanationFacts({ explanation }) {
  if (!explanation) return null;
  const changes = explanation.voice_changes || [];
  const progression = explanation.harmony?.progression;
  if (!changes.length && !progression) return null;
  return (
    <div className="explanation-facts">
      {progression && progression !== "?" && <span className="roman-tag">{progression}</span>}
      {changes.map((change) => (
        <span className="voice-change" key={change.voice}>
          <span className="voice-change-label">{change.voice_label}</span>
          <PitchChange from={change.from_name} to={change.to_name} />
        </span>
      ))}
    </div>
  );
}

function percent(value) {
  return Number.isFinite(Number(value)) ? `${Math.round(Number(value) * 100)}%` : "—";
}

function fixed(value, digits = 3) {
  return Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : "—";
}

/** Solver mathematics, shown only when Diagnostics is switched on. */
export function DiagnosticsBlock({ diagnostics }) {
  if (!diagnostics) return null;
  return (
    <details className="diagnostics-block" open>
      <summary>Research diagnostics</summary>
      <dl>
        <div><dt>Uncertainty</dt><dd className="mono">{percent(diagnostics.uncertainty)}</dd></div>
        <div><dt>Top-2 margin</dt><dd className="mono">{percent(diagnostics.top2_margin)}</dd></div>
        <div><dt>τ</dt><dd className="mono">{fixed(diagnostics.tau_threshold, 4)}</dd></div>
        <div><dt>NLL (input → fix)</dt><dd className="mono">{fixed(diagnostics.input_nll, 4)} → {fixed(diagnostics.repaired_nll, 4)}</dd></div>
        <div><dt>NLL Δ</dt><dd className="mono">{fixed(diagnostics.nll_delta, 4)}</dd></div>
        <div><dt>Rule codes</dt><dd className="mono">{(diagnostics.rule_codes || []).join(", ") || "none"}</dd></div>
      </dl>
    </details>
  );
}
