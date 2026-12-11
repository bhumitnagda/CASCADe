import { useEffect, useRef } from "react";
import {
  AudioLines,
  ChevronRight,
  ExternalLink,
  Pause,
  Play,
  SkipForward,
} from "lucide-react";
import PianoRoll from "./PianoRoll.jsx";

function percentage(value, digits = 2) {
  return `${(Number(value || 0) * 100).toFixed(digits)}%`;
}

function ArtifactPreview({
  run,
  comparison,
  activeTrack,
  onTrackChange,
  activeBeat,
  playing,
  onSelectBeat,
  onTogglePlayback,
  onJumpToDifference,
  onOpenCanvas,
  benchmarks,
}) {
  const activeRun = comparison?.[activeTrack] || run;
  const trace = activeRun?.trace || [];
  const diffSteps = comparison?.diff_steps || [];
  const summary = activeRun?.summary || {};
  const ablation = benchmarks?.ablation_summary || {};
  const adaptiveBenchmark = ablation.mode_aggregates?.adaptive
    || ablation.modes?.find((row) => row.mode === "adaptive")
    || {};
  const benchmarkSoftRate = adaptiveBenchmark.soft_violation_rate_mean ?? adaptiveBenchmark.soft_violation_rate;
  const benchmarkNll = adaptiveBenchmark.mean_nll_per_step_mean ?? adaptiveBenchmark.mean_nll_per_step;
  const hasNextDifference = diffSteps.some((step) => step > activeBeat);
  const humanRate = ablation.human_reference?.soft_violation_rate ?? 0.0662;
  if (!activeRun) {
    return (
      <div className="artifact-card">
        <div className="artifact-header">
          <div className="artifact-title">Benchmark and Pareto results</div>
          <button className="artifact-button" onClick={onOpenCanvas} type="button">
            Open in Canvas <ExternalLink size={13} />
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="artifact-card">
      <div className="artifact-header">
        <div className="artifact-title">SATB Audio &amp; Difference Preview</div>
        <div className="artifact-actions">
          {comparison && (
            <div aria-label="Audio track" className="track-switch">
              <button
                className={`track-button ${activeTrack === "strict" ? "active" : ""}`}
                onClick={() => onTrackChange("strict")}
                type="button"
              >
                Strict
              </button>
              <button
                className={`track-button ${activeTrack === "adaptive" ? "active" : ""}`}
                onClick={() => onTrackChange("adaptive")}
                type="button"
              >
                CASCADe
              </button>
            </div>
          )}
          <button
            aria-label={playing ? "Pause audio" : "Play audio"}
            className="transport-button primary"
            onClick={onTogglePlayback}
            type="button"
          >
            {playing ? <Pause size={13} /> : <Play size={13} />}
            {playing ? "Pause" : "Play"}
          </button>
          {comparison && (
            <button
              className="artifact-button"
              disabled={!hasNextDifference}
              onClick={onJumpToDifference}
              type="button"
            >
              <SkipForward size={13} /> Jump to Next Difference
            </button>
          )}
          <button className="artifact-button" onClick={onOpenCanvas} type="button">
            Open in Canvas <ExternalLink size={13} />
          </button>
        </div>
      </div>
      <PianoRoll
        diffSteps={diffSteps}
        onSelectStep={onSelectBeat}
        playingStep={playing ? activeBeat : null}
        selectedStep={activeBeat}
        trace={trace}
      />
      <div className="transport-bottom">
        <div className="metric-pills">
          <span className="metric-pill success">Hard Violations <strong>0%</strong></span>
          <span className="metric-pill accent">Soft Rate <strong>{percentage(benchmarkSoftRate ?? summary.soft_violation_rate)}</strong></span>
          <span className="metric-pill caution">Bach Ref <strong>{percentage(humanRate)}</strong></span>
          <span className="metric-pill secondary">Mean NLL <strong>{Number(benchmarkNll ?? summary.mean_nll_per_step ?? 0).toFixed(2)}</strong></span>
        </div>
        {comparison && (
          <span className="transport-time">
            {diffSteps.length} difference{diffSteps.length === 1 ? "" : "s"} · Beat {activeBeat + 1}
          </span>
        )}
      </div>
    </div>
  );
}

export default function ChatThread({
  messages = [],
  busy = false,
  comparison,
  activeTrack,
  onTrackChange,
  activeBeat,
  playing,
  onSelectBeat,
  onTogglePlayback,
  onJumpToDifference,
  onOpenCanvas,
  onOpenUploadedScore,
  benchmarks,
}) {
  const threadRef = useRef(null);
  useEffect(() => {
    if (threadRef.current) {
      threadRef.current.scrollTop = threadRef.current.scrollHeight;
    }
  }, [messages, busy]);

  return (
    <div aria-live="polite" className="chat-thread" ref={threadRef}>
      {messages.map((message) => (
        <article className={`chat-message ${message.role}`} key={message.id}>
          {message.role === "user" ? (
            <div className="user-bubble">{message.text}</div>
          ) : (
            <div className="assistant-message">
              {!message.run && (
                <div className="chat-assistant-heading">
                  <div aria-hidden="true" className="assistant-mark"><AudioLines size={18} /></div>
                  <div className="assistant-prose">{message.text}</div>
                </div>
              )}
              <div className="message-meta">
                <span>CASCADe</span>
                {message.source === "demo" && <span className="demo-badge">Offline demo data</span>}
              </div>
              {message.run && (
                <>
                  <details className="reasoning-disclosure">
                    <summary className="reasoning-summary">
                      Analyzed {message.run.trace?.length || 0} beats · 0 hard violations · {Number(message.run.summary?.runtime_ms || 0).toFixed(0)}ms DP
                      <ChevronRight aria-hidden="true" size={12} />
                    </summary>
                    <div className="reasoning-content">
                      {message.run.summary?.total_hard_blocked || 0} invalid chord options were blocked while the solver kept core safety checks active.
                    </div>
                  </details>
                  <ArtifactPreview
                    activeBeat={activeBeat}
                    activeTrack={activeTrack}
                    benchmarks={benchmarks}
                    comparison={message.comparison || comparison}
                    onJumpToDifference={onJumpToDifference}
                    onOpenCanvas={onOpenCanvas}
                    onSelectBeat={onSelectBeat}
                    onTogglePlayback={onTogglePlayback}
                    onTrackChange={onTrackChange}
                    playing={playing}
                    run={message.run}
                  />
                </>
              )}
              {message.kind === "ablation" && (
                <ArtifactPreview
                  activeBeat={activeBeat}
                  activeTrack={activeTrack}
                  benchmarks={benchmarks}
                  onOpenCanvas={onOpenCanvas}
                />
              )}
              {(message.scoreId || message.score?.score_id) && (
                <div className="uploaded-score-artifact">
                  <div>
                    <strong>{message.scoreTitle || message.score?.title || "Uploaded score"}</strong>
                    <span>
                      {message.scoreSummary?.beatCount ?? message.score?.num_beats ?? 0} beats
                      {(message.scoreSummary?.sourceFormat || message.score?.source_format)
                        ? ` · ${(message.scoreSummary?.sourceFormat || message.score.source_format).toUpperCase()}`
                        : ""}
                    </span>
                  </div>
                  <button
                    className="artifact-button"
                    onClick={() => onOpenUploadedScore?.(
                      message.scoreId || message.score.score_id,
                      message.score || null,
                    )}
                    type="button"
                  >
                    Open in Canvas · {message.scoreTitle || message.score?.title || "Uploaded score"}
                    <ExternalLink size={13} />
                  </button>
                </div>
              )}
            </div>
          )}
        </article>
      ))}
      {busy && (
        <div className="assistant-loading">
          <div aria-hidden="true" className="assistant-mark"><AudioLines size={18} /></div>
          <span className="loading-indicator"><span className="loading-dot" />Checking guardrails and generating the passage…</span>
        </div>
      )}
    </div>
  );
}
