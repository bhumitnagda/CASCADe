import { useEffect, useMemo, useRef, useState } from "react";
import { Play, Undo2 } from "lucide-react";
import {
  applyAlternative,
  askHarmonyCoach,
  undoConstraints,
} from "../api/cascadeApi.js";
import {
  DiagnosticsBlock,
  ExplanationFacts,
  MusicalText,
  PitchChange,
} from "./musicalText.jsx";

const VOICE_LABELS = { S: "Soprano", A: "Alto", T: "Tenor", B: "Bass" };
const ENSEMBLE_LABELS = {
  string_quartet: { S: "Violin I", A: "Violin II", T: "Viola", B: "Cello" },
};

function locationCode(measure, beat) {
  const beatText = Number.isInteger(Number(beat)) ? Number(beat) : Number(beat).toFixed(1);
  return `M${measure ?? "?"}·B${beatText ?? "?"}`;
}

function AlternativeCard({ alternative, voiceNames, voiceLabels, onPreview, onApply, applying, applied }) {
  return (
    <article className="alt-card" data-testid="alternative-card">
      <header>
        <b>{alternative.title}</b>
        <span className="alt-character">{alternative.character}</span>
      </header>
      <p className="alt-description">{alternative.description}</p>
      <div aria-label="Voicing" className="alt-chord">
        {voiceNames.map((voice) => {
          const changed = alternative.changed_voices.includes(voice);
          return (
            <span className={`alt-voice${changed ? " changed" : ""}`} key={voice}>
              <small>{voiceLabels[voice] || voice}</small>
              {changed ? (
                <PitchChange from={alternative.current_notes[voice]} to={alternative.focus_notes[voice]} />
              ) : (
                <span className="pitch-pill">{alternative.focus_notes[voice]}</span>
              )}
            </span>
          );
        })}
      </div>
      <p className="alt-summary">
        <MusicalText text={alternative.musical_explanation?.musician_summary} />
      </p>
      <footer>
        <button onClick={() => onPreview(alternative)} type="button">
          <Play aria-hidden="true" size={12} />
          Preview
        </button>
        <button
          className="primary"
          disabled={applying || applied}
          onClick={() => onApply(alternative)}
          type="button"
        >
          {applied ? "Applied" : "Apply"}
        </button>
      </footer>
    </article>
  );
}

function UndoStrip({ banner, onUndo, undone, busy }) {
  const parts = [...(banner.pinned || [])];
  const adjusted = (banner.adjusted_voices || []).map((voice) => banner.voiceLabels?.[voice] || voice);
  if (adjusted.length) parts.push(`Adjusted ${adjusted.join(" & ")}`);
  parts.push(`${banner.hard_errors ?? 0} hard errors`);
  return (
    <div className={`undo-strip${undone ? " undone" : ""}`} role="status">
      <span><MusicalText text={undone ? "Undone — constraint removed" : parts.join(" · ")} /></span>
      {!undone && (
        <button disabled={busy} onClick={onUndo} type="button">
          <Undo2 aria-hidden="true" size={12} />
          Undo
        </button>
      )}
    </div>
  );
}

export default function HarmonyCoach({
  score,
  selectedStep,
  activeVoice,
  diagnostics,
  onScoreUpdate,
  onPreview,
  onPreferenceChange,
}) {
  const [messages, setMessages] = useState([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const threadRef = useRef(null);
  const scoreId = score?.score_id;
  const voiceNames = score?.voice_names || ["S", "A", "T", "B"];
  const voiceLabels = useMemo(
    () => ({ ...VOICE_LABELS, ...(ENSEMBLE_LABELS[score?.ensemble_profile] || {}) }),
    [score?.ensemble_profile],
  );

  useEffect(() => {
    setMessages([]);
    setError("");
  }, [scoreId]);

  useEffect(() => {
    const node = threadRef.current;
    if (node) node.scrollTop = node.scrollHeight;
  }, [messages]);

  const card = useMemo(
    () => (score?.audit_cards || []).find((item) => Number(item.step) === Number(selectedStep)),
    [score, selectedStep],
  );
  const beatMeta = useMemo(
    () => (score?.active_beats || []).find((item) => Number(item.step) === Number(selectedStep)),
    [score, selectedStep],
  );
  const focusVoice = useMemo(() => {
    if (activeVoice && voiceNames.includes(activeVoice)) return activeVoice;
    const changed = card?.changed_voices?.[0];
    const voice = typeof changed === "string" ? changed : changed?.voice;
    return voice || card?.offending_voices?.[0] || voiceNames[0];
  }, [activeVoice, card, voiceNames]);
  const contextLabel = useMemo(() => {
    if (!score) return "";
    const measure = card?.measure ?? beatMeta?.measure;
    const beat = card?.beat ?? beatMeta?.beat;
    const where = locationCode(measure, beat);
    const from = card?.original_notes?.[focusVoice];
    const to = card?.repaired_notes?.[focusVoice];
    return { where, voice: voiceLabels[focusVoice] || focusVoice, from, to };
  }, [beatMeta, card, focusVoice, score, voiceLabels]);

  const chips = [
    "Why this note change?",
    `Keep original ${voiceLabels[focusVoice] || "Soprano"} & re-voice inner parts`,
    "Show 3 harmonic alternatives",
  ];

  const send = async (text) => {
    const message = text.trim();
    if (!message || busy || !scoreId) return;
    setDraft("");
    setError("");
    setBusy(true);
    const userEntry = { id: `u-${Date.now()}`, role: "user", text: message };
    setMessages((current) => [...current, userEntry]);
    try {
      const reply = await askHarmonyCoach({
        scoreId,
        message,
        selectedStep,
        selectedMeasure: card?.measure ?? beatMeta?.measure,
        activeVoice: focusVoice,
        history: messages.map((entry) => ({ role: entry.role, text: entry.text })),
        includeDiagnostics: diagnostics,
      });
      if (reply.score) {
        onScoreUpdate?.(reply.score);
        onPreferenceChange?.();
      }
      setMessages((current) => [
        ...current,
        {
          id: `a-${Date.now()}`,
          role: "assistant",
          text: reply.reply,
          intent: reply.intent,
          explanation: reply.explanation,
          alternatives: reply.alternatives,
          banner: reply.banner ? { ...reply.banner, voiceLabels } : null,
          source: reply.reply_source,
          undone: false,
          applied: {},
        },
      ]);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  };

  const patchMessage = (id, patch) => setMessages((current) => current.map(
    (entry) => (entry.id === id ? { ...entry, ...patch } : entry),
  ));

  const undo = async (entry) => {
    setBusy(true);
    setError("");
    try {
      const result = await undoConstraints(scoreId);
      onScoreUpdate?.(result.score);
      onPreferenceChange?.();
      patchMessage(entry.id, { undone: true });
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  };

  const apply = async (entry, alternative) => {
    setBusy(true);
    setError("");
    try {
      const result = await applyAlternative(scoreId, alternative.alternative_id);
      onScoreUpdate?.(result.score);
      onPreferenceChange?.();
      patchMessage(entry.id, { applied: { ...entry.applied, [alternative.alternative_id]: true } });
      setMessages((current) => [
        ...current,
        {
          id: `s-${Date.now()}`,
          role: "assistant",
          text: `Applied “${alternative.title}” at ${alternative.location}.`,
          banner: {
            pinned: [`${alternative.title} at ${alternative.location}`],
            adjusted_voices: alternative.changed_voices,
            hard_errors: result.hard_errors ?? 0,
            voiceLabels,
          },
          undone: false,
          applied: {},
        },
      ]);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  };

  if (!score) return null;
  return (
    <div className="coach-pane">
      <div className="coach-context" aria-live="polite">
        <span className="coach-context-label">Inspecting</span>
        <span className="loc-pill">{contextLabel.where}</span>
        <span>· {contextLabel.voice}</span>
        {contextLabel.from && contextLabel.to && contextLabel.from !== contextLabel.to && (
          <PitchChange from={contextLabel.from} to={contextLabel.to} />
        )}
      </div>
      <div className="coach-chips">
        {chips.map((chip) => (
          <button disabled={busy} key={chip} onClick={() => send(chip)} type="button">{chip}</button>
        ))}
      </div>
      <div className="coach-thread" ref={threadRef}>
        {!messages.length && (
          <p className="coach-empty">
            Ask why a note changed, keep a melody exactly as written while the other voices adapt,
            or audition three different voicings.
          </p>
        )}
        {messages.map((entry) => (
          <article className={`coach-message ${entry.role}`} key={entry.id}>
            <p><MusicalText text={entry.text} /></p>
            {entry.explanation && (
              <>
                <ExplanationFacts explanation={entry.explanation} />
                {diagnostics && <DiagnosticsBlock diagnostics={entry.explanation.research_diagnostics} />}
              </>
            )}
            {entry.alternatives?.map((alternative) => (
              <AlternativeCard
                alternative={alternative}
                applied={Boolean(entry.applied?.[alternative.alternative_id])}
                applying={busy}
                key={alternative.alternative_id}
                onApply={(item) => apply(entry, item)}
                onPreview={onPreview}
                voiceLabels={voiceLabels}
                voiceNames={voiceNames}
              />
            ))}
            {entry.banner && (
              <UndoStrip
                banner={entry.banner}
                busy={busy}
                onUndo={() => undo(entry)}
                undone={entry.undone}
              />
            )}
          </article>
        ))}
        {busy && <p className="coach-thinking">Listening to the voices…</p>}
        {error && <p className="coach-error" role="alert">{error}</p>}
      </div>
      <form
        className="coach-composer"
        onSubmit={(event) => {
          event.preventDefault();
          void send(draft);
        }}
      >
        <input
          aria-label="Ask the Harmony Coach"
          onChange={(event) => setDraft(event.target.value)}
          placeholder="Ask about this passage…"
          value={draft}
        />
        <button aria-label="Send to Harmony Coach" disabled={busy || !draft.trim()} type="submit">↑</button>
      </form>
    </div>
  );
}
