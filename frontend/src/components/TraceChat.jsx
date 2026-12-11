import { useEffect, useRef, useState } from "react";
import ModeSelector from "./ModeSelector.jsx";

const MODE_NAMES = {
  always_relaxed: "Always-Relaxed",
  strict: "Strict",
  fixed_soft: "Fixed Soft",
  scheduled: "Scheduled",
  adaptive: "CASCADe (Smart Guardrails)",
};

export default function TraceChat({
  result,
  mode,
  modes,
  tau,
  penaltyWeight,
  selectedStep,
  answer,
  loading,
  presetTitle,
  onAsk,
  onSelectStep,
  onJumpToBeat,
  onModeChange,
  onRefresh,
  onExportScore,
  onOpenUploadedScore,
  score = null,
  fidelityGamma = 1.5,
  onToggleFix,
  onFidelityGammaChange,
  onHearLoop,
  onMagnifyDefect,
  magnifyPhase = null,
  magnifyStep = null,
  conversationMessages = [],
}) {
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]);
  const feedRef = useRef(null);
  const endRef = useRef(null);
  const uploadedConversationEndRef = useRef(null);
  const handledAnswerRef = useRef(answer);
  const trace = result?.trace || [];
  const peakStep = trace.reduce(
    (best, item, index) =>
      Number(item.uncertainty) > Number(trace[best]?.uncertainty ?? -Infinity)
        ? index
        : best,
    0,
  );

  useEffect(() => {
    if (score) return;
    if (!result) return;
    const firstRelaxedStep = trace.findIndex((beat) => beat.soft_violations?.length);
    const recommendedStep = firstRelaxedStep >= 0
      ? firstRelaxedStep
      : result.preset?.first_diff_step ?? peakStep;
    setMessages([
      {
        role: "user",
        text: `Create ${trace.length} beats of harmony for ${presetTitle} using ${MODE_NAMES[mode] || mode}.`,
      },
      {
        role: "assistant",
        text: result.run_narrative || "The harmony is ready to explore.",
        focusStep: recommendedStep,
        narrative: true,
      },
    ]);
  }, [mode, peakStep, presetTitle, result, score, trace]);

  useEffect(() => {
    if (score) {
      setMessages([]);
    }
  }, [score?.score_id]);

  useEffect(() => {
    if (answer && answer !== handledAnswerRef.current) {
      setMessages((current) => [
        ...current,
        {
          role: "assistant",
          text: answer.answer,
          focusStep: answer.focus_step,
        },
      ]);
    }
    handledAnswerRef.current = answer;
  }, [answer]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, loading]);

  useEffect(() => {
    if (score && conversationMessages.length) {
      uploadedConversationEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }, [conversationMessages, score?.score_id]);

  const ask = (text) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    setMessages((current) => [...current, { role: "user", text: trimmed }]);
    setQuestion("");
    void onAsk(trimmed);
  };

  const submit = (event) => {
    event.preventDefault();
    ask(question);
  };
  const suggestions = [
    `Why did Beat ${selectedStep + 1} change?`,
    "Where was the AI least sure?",
    "How many bad chords were blocked?",
  ];

  if (score) {
    const summary = score.summary || {};
    const flagged = Number(summary.rule_slips || 0) + Number(summary.critical_errors || 0);
    const auditCards = score.audit_cards || [];
    const needsAttention = auditCards.filter((card) => (
      card.quadrant === "critical_error" || card.quadrant === "rule_slip"
    ));
    const attentionSteps = new Set(needsAttention.map((card) => Number(card.step)));
    const liberties = auditCards.filter((card) => (
      card.quadrant === "expressive_liberty"
      && !attentionSteps.has(Number(card.step))
    ));
    const preservedChoices = auditCards.filter((card) => (
      (
        card.quadrant === "expressive_liberty"
        || (card.changed_voices?.length === 0 && card.quadrant !== "critical_error")
      )
      && !attentionSteps.has(Number(card.step))
    ));
    const recentConversation = conversationMessages
      .filter((message) => typeof message.text === "string");
    return (
      <section className="panel trace-chat uploaded-trace-chat">
        <div className="uploaded-audit-scroll">
          <section className="run-narrative-card">
            <span className="eyebrow">CASCADe audit</span>
            <p>{score.run_narrative}</p>
            <div className="uploaded-audit-counts">
              <span><b>{Number(summary.clean_beats || 0)}</b> clean</span>
              <span><b>{Number(summary.expressive_liberties || 0)}</b> liberties</span>
              <span className={flagged ? "status-error" : ""}><b>{flagged}</b> flagged</span>
            </div>
          </section>
          <details className="musical-thinking">
            <summary>
              Analyzed {score.num_beats || 0} beats · Preserved {liberties.length} natural musical liberties ▸
            </summary>
            <div className="musical-thinking-list">
              {preservedChoices.length ? preservedChoices.map((card) => (
                <button
                  className="musical-liberty-item"
                  key={card.step}
                  onClick={() => onSelectStep?.(Number(card.step))}
                  type="button"
                >
                  <span>Measure {card.measure ?? "—"}, Beat {card.beat ?? Number(card.step) + 1}</span>
                  <span>{card.explanation}</span>
                </button>
              )) : <span className="small-note">No expressive liberties were marked in this score.</span>}
            </div>
          </details>
          {!needsAttention.length && (
            <div className="audit-success-card" role="status">
              No counterpoint errors detected — all {score.num_beats || 0} beats look solid
            </div>
          )}
          <ModeSelector mode={mode || score.mode} modes={modes} onChange={onModeChange} />
          <label className="uploaded-gamma-control">
            <span>Fidelity to original <b>{Number(fidelityGamma).toFixed(1)}</b></span>
            <input
              max="5"
              min="0"
              onChange={(event) => onFidelityGammaChange?.(Number(event.target.value))}
              step="0.1"
              type="range"
              value={Number(fidelityGamma)}
            />
          </label>
          <div className="uploaded-audit-heading">
            <h3>Needs attention</h3>
            <span>{needsAttention.length} {needsAttention.length === 1 ? "issue" : "issues"}</span>
          </div>
          {needsAttention.length ? (
            <div className="uploaded-audit-cards">
              {needsAttention.map((card) => (
                <article
                  className={`uploaded-audit-card quadrant-${card.quadrant || "clean"}`}
                  key={card.step}
                >
                  <button
                    className="uploaded-card-main"
                    onClick={() => (
                      onJumpToBeat
                        ? onJumpToBeat(Number(card.step))
                        : onSelectStep?.(Number(card.step))
                    )}
                    type="button"
                  >
                    <span className="uploaded-card-title">
                      <b>{card.headline || `Beat ${Number(card.step) + 1}`}</b>
                      <span>
                        Beat {Number(card.step) + 1} · Measure {card.measure ?? "—"}, Beat {card.beat ?? Number(card.step) + 1}
                      </span>
                      <span className={`uploaded-fix-status ${card.accepted ? "applied" : "original"}`}>
                        {card.accepted ? "Fix Applied" : "Original Active"}
                      </span>
                    </span>
                    <span className="uploaded-card-explanation">{card.explanation}</span>
                    {(card.changed_voices?.length > 0) && (
                      <span className="uploaded-card-notes">
                        {card.changed_voices.map((change, index) => {
                          const voice = typeof change === "string" ? change : change.voice;
                          return (
                            <span key={voice || index}>
                              {voice}: {card.original_notes?.[voice] || "—"} → {card.repaired_notes?.[voice] || "—"}
                            </span>
                          );
                        })}
                      </span>
                    )}
                  </button>
                  <div className="uploaded-card-actions">
                    <button
                      className="uploaded-hear-loop"
                      onClick={() => (
                        onJumpToBeat
                          ? onJumpToBeat(Number(card.step))
                          : onSelectStep?.(Number(card.step))
                      )}
                      type="button"
                    >
                      Jump to Beat
                    </button>
                    <button
                      className="uploaded-hear-loop"
                      onClick={() => onHearLoop?.(Number(card.step))}
                      type="button"
                    >
                      Hear Loop
                    </button>
                    {score.changed_steps?.includes(Number(card.step)) && (
                      <>
                        <button
                          className="uploaded-hear-loop"
                          onClick={() => onMagnifyDefect?.(Number(card.step))}
                          type="button"
                        >
                          Magnify Defect
                        </button>
                        <button
                          className={`uploaded-fix-toggle ${card.accepted ? "accepted" : ""}`}
                          onClick={() => onToggleFix?.(Number(card.step), !card.accepted)}
                          type="button"
                        >
                          {card.accepted ? "Use Original" : "Apply Fix"}
                        </button>
                      </>
                    )}
                    {magnifyPhase && Number(magnifyStep) === Number(card.step) && (
                      <span className={`magnify-phase-badge ${magnifyPhase}`} role="status">
                        {magnifyPhase === "original"
                          ? "Defect (Original)…"
                          : "Repaired (Fixed)…"}
                      </span>
                    )}
                  </div>
                </article>
              ))}
            </div>
          ) : <p className="small-note">No counterpoint errors were found.</p>}
          {recentConversation.length > 0 && (
            <div className="uploaded-conversation">
              {recentConversation.map((message, index) => (
                <article className={`chat-message ${message.role}`} key={`${index}-${message.text}`}>
                  {message.role === "assistant" && (
                    <span aria-hidden="true" className="assistant-avatar">∿</span>
                  )}
                  <div className={message.role === "assistant" ? "assistant-bubble" : "user-prompt"}>
                    <p>{message.text}</p>
                    {message.role === "assistant" && (message.scoreId || message.score?.score_id) && (
                      <div className="uploaded-history-action">
                        <button
                          className="uploaded-history-open"
                          onClick={() => onOpenUploadedScore?.(
                            message.scoreId || message.score.score_id,
                            message.score || null,
                          )}
                          type="button"
                        >
                          Open in Canvas · {message.scoreTitle || message.score?.title || "Uploaded score"}
                        </button>
                        {(message.scoreId || message.score?.score_id) === score.score_id && (
                          <span className="active-score-badge">Active in Canvas</span>
                        )}
                      </div>
                    )}
                  </div>
                </article>
              ))}
              <div aria-hidden="true" ref={uploadedConversationEndRef} />
            </div>
          )}
        </div>
      </section>
    );
  }

  return (
    <section className="panel trace-chat">
      <header className="trace-chat-header">
        <div className="chat-heading">
          <div>
            <h2>Ask about this run</h2>
            <span className="eyebrow">{result ? `${MODE_NAMES[mode] || mode} · ${trace.length} beats` : "Preparing the selected example"}</span>
          </div>
          <button
            aria-label="Refresh generated sequence"
            className="icon-button refresh-button"
            disabled={loading}
            onClick={onRefresh}
            title={loading ? "Generating sequence" : "Regenerate sequence"}
            type="button"
          >
            {loading ? <span className="refresh-spinner" /> : "↻"}
          </button>
        </div>
      </header>

      <div className="trace-scroll" ref={feedRef}>
        {messages.map((message, index) => (
          <article className={`chat-message ${message.role}`} key={`${index}-${message.text}`}>
            {message.role === "assistant" && (
              <span aria-hidden="true" className="assistant-avatar">∿</span>
            )}
            <div className={message.role === "assistant" ? "assistant-bubble" : "user-prompt"}>
              {message.narrative && (
                <div className="trace-meta">
                  <span
                    title={`Caution limit: ${(Number(tau) * 100).toFixed(0)}% · Style-rule strength: ${Number(penaltyWeight).toFixed(2)}`}
                  >
                    {MODE_NAMES[mode] || mode} · {trace.length} beats
                  </span>
                  {result?.summary && <span>{Number(result.summary.runtime_ms).toFixed(0)} ms</span>}
                </div>
              )}
              <p>{message.text}</p>
              {Number.isInteger(message.focusStep) && (
                <button className="text-link" onClick={() => onSelectStep(message.focusStep)} type="button">
                  Inspect Beat {message.focusStep + 1} on Canvas →
                </button>
              )}
            </div>
          </article>
        ))}
        {!messages.length && (
          <div className="assistant-bubble loading-message">
            {loading ? "Loading the example and creating its harmony…" : "Connect to the local service to load an example."}
          </div>
        )}
        <div aria-hidden="true" ref={endRef} />
      </div>

      <ModeSelector mode={mode} modes={modes} onChange={onModeChange} />

      <form className="ask-panel" onSubmit={submit}>
        <div className="question-suggestions">
          {suggestions.map((text) => (
            <button className="suggestion-chip" key={text} onClick={() => ask(text)} type="button">
              {text}
            </button>
          ))}
        </div>
        <div className="ask-row">
          <input
            aria-label="Ask about this result"
            disabled={!result}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder="Ask CASCADe or modify parameters…"
            value={question}
          />
          <button aria-label="Send message" className="send-button" disabled={!result || !question.trim()} type="submit">
            ↑
          </button>
        </div>
      </form>
    </section>
  );
}
