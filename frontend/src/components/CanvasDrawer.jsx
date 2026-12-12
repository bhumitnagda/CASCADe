import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  CircleHelp,
  FileStack,
  Pause,
  Piano,
  Play,
  Upload,
} from "lucide-react";
import {
  getPreferenceProfile,
  resetPreferences,
  setScoreNotation,
} from "../api/cascadeApi.js";
import { playNoteEvents } from "../audio/satbPlayer.js";
import { setPlayhead, setPlayheadPlaying } from "../audio/playheadClock.js";
import AudioTransport from "./AudioTransport.jsx";
import DpInspector from "./DpInspector.jsx";
import HarmonyCoach from "./HarmonyCoach.jsx";
import { DiagnosticsBlock, ExplanationFacts, MusicalText } from "./musicalText.jsx";
import PianoRoll from "./PianoRoll.jsx";
// Future scope: PDF OMR — SheetOverlay is kept for a later PDF scanning workflow.
// import SheetOverlay from "./SheetOverlay.jsx";
import MidiSheetCanvas from "./MidiSheetCanvas.jsx";
import UncertaintyChart from "./UncertaintyChart.jsx";

const TABS = [
  { id: "music", label: "Piano Roll & Uncertainty", icon: Piano },
  { id: "solver", label: "DP Solver & Guardrails", icon: CircleHelp },
];
const VOICE_LABELS = {
  S: "Soprano",
  A: "Alto",
  T: "Tenor",
  B: "Bass",
};
const LAYOUT_OPTIONS = [
  ["grand_staff", "Grand Staff"],
  ["open_score", "Open Score (4-Staff)"],
];
const ENSEMBLE_OPTIONS = [
  ["choir_satb", "Choir SATB"],
  ["piano", "Piano"],
  ["string_quartet", "String Quartet"],
];
const ENSEMBLE_VOICE_LABELS = {
  string_quartet: { S: "Violin I", A: "Violin II", T: "Viola", B: "Cello" },
};

export default function CanvasDrawer({
  result,
  comparison,
  activeTrack,
  onTrackChange,
  onClose,
  benchmarks,
  selectedStep,
  onSelectStep,
  playing,
  onTogglePlayback,
  onJumpToDifference,
  bpm,
  onBpmChange,
  onRequestComparison,
  comparing,
  initialTab = "music",
  uploadedScore = null,
  mode = "adaptive",
  audioVersion = "fixed",
  onAudioVersionChange,
  issueLoopRequest = 0,
  magnifyIssueRequest = 0,
  magnifyPhase = null,
  onMagnifyRequestHandled,
  onMagnifyPhaseChange,
  onMagnifyStart,
  onUpload,
  messages = [],
  onAsk,
  onHearLoop,
  onMagnifyDefect,
  onToggleFix,
  onOpenUploadedScore,
  promptValue = "",
  onPromptChange,
  loading = false,
  onScoreUpdate,
}) {
  const [tab, setTab] = useState("music");
  const [sheetView, setSheetView] = useState("sheet");
  const [playbackSec, setPlaybackSec] = useState(0);
  const [notePlaybackActive, setNotePlaybackActive] = useState(false);
  const [mutedVoices, setMutedVoices] = useState(() => new Set());
  const [soloVoices, setSoloVoices] = useState(() => new Set());
  const [composerText, setComposerText] = useState("");
  const [sheetZoom, setSheetZoom] = useState("Fit");
  const [railMode, setRailMode] = useState("audit");
  const [diagnostics, setDiagnostics] = useState(false);
  const [notationBusy, setNotationBusy] = useState(false);
  const [notationError, setNotationError] = useState("");
  const [taste, setTaste] = useState(null);
  const previewRef = useRef(null);
  // Must keep a stable identity: AudioTransport resets playback when it changes.
  const handlePlaybackState = useCallback((active) => {
    setPlayheadPlaying(active);
    setNotePlaybackActive(active);
  }, []);
  const transportRef = useRef(null);
  const uploadRef = useRef(null);
  const mutedVoicesRef = useRef(mutedVoices);
  const soloVoicesRef = useRef(soloVoices);
  mutedVoicesRef.current = mutedVoices;
  soloVoicesRef.current = soloVoices;
  useEffect(() => {
    setTab(initialTab);
  }, [initialTab]);
  useEffect(() => {
    setSheetView("piano");
    setPlaybackSec(0);
    setNotePlaybackActive(false);
  }, [uploadedScore?.score_id]);

  const activeRun = comparison?.[activeTrack] || result;
  const uploaded = Boolean(uploadedScore);
  const activeModeLabel = {
    adaptive: "CASCADe",
    strict: "Strict",
    fixed_soft: "Fixed Soft",
    scheduled: "Scheduled",
    always_relaxed: "Always-Relaxed",
  }[mode] || mode;
  const originalBeats = uploadedScore?.original_beats || [];
  const repairedBeats = uploadedScore?.repaired_beats || [];
  const activeBeats = uploadedScore?.active_beats || repairedBeats;
  const trace = uploaded ? activeBeats : activeRun?.trace || [];
  const noteEvents = uploadedScore?.note_events || [];
  const totalDurationSec = Number(uploadedScore?.total_duration_sec || 0);
  const diffSteps = comparison?.diff_steps || [];
  const firstDifference = diffSteps.find((step) => step > selectedStep);
  const nextDifference = Number.isInteger(firstDifference)
    ? firstDifference
    : diffSteps.length ? diffSteps[0] : null;
  const diffVoicesByStep = useMemo(
    () => Object.fromEntries((uploadedScore?.audit_cards || []).map((card) => [card.step, card.changed_voices || []])),
    [uploadedScore],
  );
  const flaggedEvents = noteEvents.filter((event) => event.is_flagged);
  const selectedIssue = noteEvents.find((event) => (
    event.is_flagged && Number(event.step) === Number(selectedStep)
  )) || flaggedEvents[0];
  const issueBeatSeconds = 60 / Math.max(1, Number(uploadedScore?.tempo_bpm || bpm));
  const issueCenter = selectedIssue
    ? Number(selectedIssue.start_sec)
    : Number(selectedStep) * issueBeatSeconds;
  const issueStart = Math.max(0, issueCenter - 2 * issueBeatSeconds);
  const issueWindow = useMemo(
    () => selectedIssue
      ? [issueStart, Math.min(totalDurationSec, issueStart + 4 * issueBeatSeconds)]
      : null,
    [issueStart, issueBeatSeconds, selectedIssue, totalDurationSec],
  );
  const flaggedSteps = useMemo(
    () => (uploadedScore?.flagged_measures || [])
      .map((flag) => Number(flag.step))
      .filter(Number.isInteger)
      .sort((left, right) => left - right),
    [uploadedScore?.flagged_measures],
  );
  const selectedCard = (uploadedScore?.audit_cards || []).find(
    (card) => Number(card.step) === Number(selectedStep),
  );
  const selectedExplanation = selectedCard?.musical_explanation || null;
  const ensembleProfile = uploadedScore?.ensemble_profile || "choir_satb";
  const layoutChoice = uploadedScore?.layout || null;
  const scoreSignature = `${uploadedScore?.score_id}|${(uploadedScore?.accepted_steps || []).join(",")}|${uploadedScore?.can_undo}`;
  const refreshTaste = () => {
    getPreferenceProfile().then(setTaste).catch(() => setTaste(null));
  };
  useEffect(() => {
    if (!uploaded) return;
    refreshTaste();
  }, [uploaded, scoreSignature]);
  const changeNotation = async (patch) => {
    if (!uploadedScore?.score_id || notationBusy) return;
    setNotationBusy(true);
    setNotationError("");
    try {
      const result = await setScoreNotation(uploadedScore.score_id, {
        layout: patch.layout || layoutChoice || "grand_staff",
        ensembleProfile: patch.ensembleProfile || ensembleProfile,
      });
      onScoreUpdate?.({
        ...uploadedScore,
        sheet_musicxml: result.sheet_musicxml,
        layout: result.layout,
        ensemble_profile: result.ensemble_profile,
        notation: result.notation,
      });
    } catch (error) {
      setNotationError(error.message);
    } finally {
      setNotationBusy(false);
    }
  };
  const previewAlternative = async (alternative) => {
    try {
      if (notePlaybackActive) transportRef.current?.toggle();
      previewRef.current?.stop?.();
      previewRef.current = await playNoteEvents(alternative.note_events, {
        instrument: "piano",
        version: "fixed",
        onStop: () => { previewRef.current = null; },
      });
    } catch (error) {
      setNotationError(`Preview failed: ${error.message}`);
    }
  };
  useEffect(() => () => previewRef.current?.stop?.(), []);

  // Map a playback time to its beat step. Only flagged notes carry a step, so
  // unflagged notes are resolved through the beat grid (never "step 0").
  const stepAtSeconds = (seconds) => {
    const event = noteEvents.find((item) => (
      Number(item.start_sec) <= seconds
      && Number(item.start_sec) + Number(item.duration_sec) > seconds
    ));
    if (!event) return null;
    if (Number.isInteger(event.step)) return event.step;
    const offsets = uploadedScore?.beat_offsets_ql || [];
    const ql = Number(event.offset_ql);
    if (!offsets.length || !Number.isFinite(ql)) return null;
    let step = null;
    for (let index = 0; index < offsets.length; index += 1) {
      if (offsets[index] <= ql + 1e-6) step = index;
      else break;
    }
    return step;
  };
  const selectAndSeek = (step) => {
    const targetStep = Number(step);
    onSelectStep?.(targetStep);
    const event = noteEvents.find((item) => Number(item.step) === targetStep);
    const seconds = event
      ? Number(event.start_sec)
      : targetStep * 60 / Math.max(1, Number(bpm));
    setPlaybackSec(seconds);
    transportRef.current?.seekTo(seconds);
  };
  const handleSeek = (seconds, options = {}) => {
    const target = Math.max(0, Math.min(totalDurationSec, Number(seconds) || 0));
    setPlaybackSec(target);
    if (options.preview) return;
    if (options.continuePlayback || options.play) {
      transportRef.current?.seekAndPlay(target, audioVersion);
      return;
    }
    transportRef.current?.seekTo(target);
  };
  useEffect(() => {
    const onJump = (event) => {
      if (!flaggedSteps.length) return;
      const direction = event.detail?.direction === "previous" ? -1 : 1;
      const current = Number(selectedStep);
      const target = direction > 0
        ? flaggedSteps.find((step) => step > current) ?? flaggedSteps[0]
        : [...flaggedSteps].reverse().find((step) => step < current)
          ?? flaggedSteps[flaggedSteps.length - 1];
      selectAndSeek(target);
    };
    const onToggle = () => transportRef.current?.toggle();
    window.addEventListener("cascade:jump-flagged", onJump);
    window.addEventListener("cascade:toggle-transport", onToggle);
    return () => {
      window.removeEventListener("cascade:jump-flagged", onJump);
      window.removeEventListener("cascade:toggle-transport", onToggle);
    };
  });
  const toggleMute = (voice) => {
    if (soloVoicesRef.current.has(voice)) return;
    setMutedVoices((current) => {
      if (soloVoicesRef.current.has(voice)) return current;
      const next = new Set(current);
      if (next.has(voice)) next.delete(voice);
      else next.add(voice);
      return next;
    });
  };
  const toggleSolo = (voice) => {
    if (mutedVoicesRef.current.has(voice)) return;
    setSoloVoices((current) => {
      if (mutedVoicesRef.current.has(voice)) return current;
      const next = new Set(current);
      if (next.has(voice)) next.delete(voice);
      else next.add(voice);
      return next;
    });
  };

  return (
    <div aria-label="Interactive Studio" className="studio-shell">
      <header className={`studio-topbar${uploaded ? " has-view-switch" : ""}`}>
        <div className="studio-brand">
          <span className="studio-brand-mark"><FileStack aria-hidden="true" size={16} /></span>
          <div className="studio-brand-copy">
            <b className="studio-app-title">CASCADe</b>
            <span className="studio-score-title" title={uploadedScore?.title || activeRun?.preset?.title}>
              {uploadedScore?.title || activeRun?.preset?.title || "Canvas"}
            </span>
            <span className="studio-meta">
              {uploaded
                ? `${uploadedScore?.voice_names?.length || 0}v · ${uploadedScore?.key_signature || "—"} · ${uploadedScore?.num_beats || 0} beats`
                : `${trace.length} beats`}
            </span>
          </div>
        </div>
        {uploaded && (
          <div aria-label="Studio view" className="studio-view-switch" role="group">
              {[
                ["sheet", "Sheet Score"],
                ["piano", "Piano Roll"],
                ["confidence", "Confidence"],
              ].map(([value, label]) => (
                <button aria-pressed={sheetView === value} className={sheetView === value ? "active" : ""} key={value} onClick={() => setSheetView(value)} type="button">{label}</button>
              ))}
          </div>
        )}
        <div className="studio-top-actions">
          {uploaded && sheetView === "sheet" && (
            <div className="studio-top-zoom" role="group" aria-label="Notation zoom">
              {["Fit", "75%", "100%", "125%"].map((level) => (
                <button
                  aria-pressed={sheetZoom === level}
                  className={sheetZoom === level ? "active" : ""}
                  key={level}
                  onClick={() => setSheetZoom(level)}
                  type="button"
                >
                  {level}
                </button>
              ))}
            </div>
          )}
          <span aria-label="Active guardrail mode" className="studio-active-mode">
            Active · {activeModeLabel}
          </span>
          <span className="studio-reference-badge">Bach 100 Ref: 6.62%</span>
          <button
            aria-label={notePlaybackActive ? "Pause" : "Play"}
            className={`studio-play-button${notePlaybackActive ? " active" : ""}`}
            onClick={() => transportRef.current?.toggle()}
            type="button"
          >
            {notePlaybackActive ? <Pause size={14} /> : <Play size={14} />}
            {notePlaybackActive ? "Pause" : "Play"}
          </button>
          <button className="studio-close-button" onClick={onClose} type="button">Close Canvas</button>
        </div>
      </header>
      <div className="studio-body">
        <aside className="studio-chat-rail" aria-label="CASCADe audit and chat">
          {uploaded && (
            <div aria-label="Left rail mode" className="rail-switch" role="tablist">
              {[["audit", "Audit Notes"], ["coach", "Harmony Coach"]].map(([value, label]) => (
                <button
                  aria-selected={railMode === value}
                  className={railMode === value ? "active" : ""}
                  key={value}
                  onClick={() => setRailMode(value)}
                  role="tab"
                  type="button"
                >
                  {label}
                </button>
              ))}
            </div>
          )}
          <div className="rail-panes">
            <div aria-hidden={railMode !== "audit"} className={`rail-pane${railMode === "audit" ? " active" : ""}`}>
            {uploaded ? (
              <>
                <div className="studio-chat-scroll">
                  <section className="studio-audit-summary">
                    <h2>CASCADe audit</h2>
                    <p>{uploadedScore.run_narrative}</p>
                    <div className="studio-audit-counts">
                      <span>{uploadedScore.summary?.clean_beats || 0} clean</span>
                      <span>{uploadedScore.summary?.expressive_liberties || 0} liberties</span>
                      <span>{(uploadedScore.summary?.rule_slips || 0) + (uploadedScore.summary?.critical_errors || 0)} flagged</span>
                    </div>
                  </section>
                  <details className="studio-liberties">
                    <summary>Analyzed {uploadedScore.num_beats || 0} beats · Preserved {uploadedScore.summary?.expressive_liberties || 0} natural musical liberties</summary>
                    {(uploadedScore.audit_cards || []).filter((card) => card.quadrant === "expressive_liberty").map((card) => (
                      <button key={card.step} onClick={() => selectAndSeek(card.step)} type="button">
                        M{card.measure ?? "—"} · Beat {card.beat ?? Number(card.step) + 1} — {card.explanation}
                      </button>
                    ))}
                  </details>
                  <section className="studio-solver-summary">
                    <span className="studio-mode-pill">{activeModeLabel}</span>
                    <div><span>Fidelity to original</span><b>{Number(uploadedScore.fidelity_gamma || 0).toFixed(1)}</b></div>
                    <div><span>Needs attention</span><b>{uploadedScore.audit_cards?.filter((card) => ["rule_slip", "critical_error"].includes(card.quadrant)).length || 0} issues</b></div>
                  </section>
                  <section className="studio-attention">
                    <h3>Needs attention</h3>
                    {(uploadedScore.audit_cards || []).filter((card) => ["rule_slip", "critical_error"].includes(card.quadrant)).map((card) => {
                      const changes = card.changed_voices || [];
                      return (
                        <article className="studio-defect-card" key={card.step}>
                          <div className="studio-defect-title">
                            <b>{card.quadrant === "critical_error" ? "Critical score issue" : "Possible rule slip"}</b>
                            <span className={card.accepted ? "fixed" : "original"}>{card.accepted ? "Fix Applied" : "Original Active"}</span>
                          </div>
                          <span>Beat {Number(card.step) + 1} · Measure {card.measure ?? "—"}, Beat {card.beat ?? Number(card.step) + 1}</span>
                          <p>
                            {card.musical_explanation?.musician_summary
                              ? <MusicalText text={card.musical_explanation.musician_summary} />
                              : card.explanation}
                          </p>
                          {changes.map((change, index) => {
                            const voice = typeof change === "string" ? change : change.voice;
                            return <span className="studio-diff-pill" key={voice || index}>{voice}: {card.original_notes?.[voice] || "—"} → {card.repaired_notes?.[voice] || "—"}</span>;
                          })}
                          <div className="studio-defect-actions">
                            <button onClick={() => selectAndSeek(card.step)} type="button">Jump to Beat</button>
                            <button onClick={() => onHearLoop?.(Number(card.step))} type="button">Hear Loop</button>
                            <button onClick={() => onMagnifyDefect?.(Number(card.step))} type="button">Magnify Defect</button>
                            {uploadedScore.changed_steps?.includes(Number(card.step)) && (
                              <button onClick={() => onToggleFix?.(Number(card.step), !card.accepted)} type="button">{card.accepted ? "Use Original" : "Apply Fix"}</button>
                            )}
                          </div>
                        </article>
                      );
                    })}
                  </section>
                  <section className="studio-session-thread">
                    {messages.filter((message) => typeof message.text === "string").map((message, index) => (
                      <article className={`chat-message ${message.role}`} key={message.id || `${index}-${message.text}`}>
                        <p>{message.text}</p>
                        {message.role === "assistant" && message.scoreId && (
                          <div className="uploaded-history-action">
                            <button
                              className="uploaded-history-open"
                              onClick={() => onOpenUploadedScore?.(message.scoreId)}
                              type="button"
                            >
                              Open in Canvas · {message.scoreTitle || "Uploaded score"}
                            </button>
                            {message.scoreId === uploadedScore.score_id && (
                              <span className="active-score-badge">Active in Canvas</span>
                            )}
                          </div>
                        )}
                      </article>
                    ))}
                  </section>
                </div>
                <form
                  className="studio-composer"
                  onSubmit={(event) => {
                    event.preventDefault();
                    const prompt = composerText.trim() || promptValue.trim();
                    if (!prompt) return;
                    if (onPromptChange) onPromptChange("");
                    setComposerText("");
                    void onAsk?.(prompt);
                  }}
                >
                  <input
                    accept=".mid,.midi,.musicxml,.mxl,.xml"
                    className="visually-hidden"
                    onChange={(event) => {
                      const file = event.target.files?.[0];
                      if (file) onUpload?.(file);
                      event.target.value = "";
                    }}
                    ref={uploadRef}
                    type="file"
                  />
                  <button aria-label="Upload MIDI" onClick={() => uploadRef.current?.click()} type="button"><Upload size={14} /></button>
                  <input
                    aria-label="Ask about a beat or fix"
                    onChange={(event) => setComposerText(event.target.value)}
                    placeholder="Ask about a beat or fix..."
                    value={composerText}
                  />
                  <button aria-label="Send message" disabled={loading || !(composerText.trim() || promptValue.trim())} type="submit">↑</button>
                </form>
              </>
            ) : (
              <div className="studio-chat-scroll"><p className="studio-chat-narrative">{activeRun?.run_narrative || "Explore the active Bach run."}</p></div>
            )}
            </div>
            {uploaded && (
              <div aria-hidden={railMode !== "coach"} className={`rail-pane${railMode === "coach" ? " active" : ""}`}>
                <HarmonyCoach
                  diagnostics={diagnostics}
                  onPreferenceChange={refreshTaste}
                  onPreview={previewAlternative}
                  onScoreUpdate={onScoreUpdate}
                  score={uploadedScore}
                  selectedStep={selectedStep}
                />
              </div>
            )}
          </div>
          </aside>
        <main className="studio-center">
      {uploaded && (
        <div aria-label="Studio options" className="studio-toolbar" role="toolbar">
          {sheetView === "sheet" && (
            <div aria-label="Score layout" className="seg-control" role="group">
              <span className="seg-label">Score Layout</span>
              {LAYOUT_OPTIONS.map(([value, label]) => (
                <button
                  aria-pressed={layoutChoice === value}
                  className={layoutChoice === value ? "active" : ""}
                  disabled={notationBusy}
                  key={value}
                  onClick={() => changeNotation({ layout: value })}
                  type="button"
                >
                  {label}
                </button>
              ))}
            </div>
          )}
          <label className="select-control">
            <span className="seg-label">Ensemble / Clefs</span>
            <select
              aria-label="Ensemble and clefs"
              disabled={notationBusy}
              onChange={(event) => changeNotation({ ensembleProfile: event.target.value })}
              value={ensembleProfile}
            >
              {ENSEMBLE_OPTIONS.map(([value, label]) => (
                <option key={value} value={value}>{label}</option>
              ))}
            </select>
          </label>
          <button
            aria-pressed={diagnostics}
            className={`diagnostics-pill${diagnostics ? " on" : ""}`}
            onClick={() => setDiagnostics((value) => !value)}
            type="button"
          >
            Diagnostics: {diagnostics ? "On" : "Off"}
          </button>
          {notationError && <span className="toolbar-error" role="alert">{notationError}</span>}
        </div>
      )}
      {!uploaded && (
        <div aria-label="Canvas views" className="canvas-tabs" role="tablist">
          {TABS.map(({ id, label, icon: Icon }) => (
            <button
              aria-selected={tab === id}
              className={`tab-button ${tab === id ? "active" : ""}`}
              key={id}
              onClick={() => setTab(id)}
              role="tab"
              type="button"
            >
              <Icon aria-hidden="true" size={14} />
              {label}
            </button>
          ))}
        </div>
      )}
      {/* Future scope: PDF OMR — no PDF upload, page picker, or SheetOverlay is active in the studio UI. */}
      <div className="studio-stage-scroll">
        {((uploaded && sheetView !== "confidence") || (!uploaded && tab === "music")) && (
          <>
            <section className="canvas-panel">
              <div className="panel-heading uploaded-canvas-heading">
                <div>
                  <h3>{uploaded ? `${uploadedScore.voice_names?.length || 0}-Voice Score` : "Four-Voice SATB Piano Roll"}</h3>
                  <p>{uploaded ? "Source-timed playback and notation preserve the uploaded score." : "Click a beat to sync the notes, chart, and explanation."}</p>
                </div>
                {uploaded && (
                  <div aria-label="Canvas layout" className="canvas-view-toggle" role="group">
                    {[
                      ["sheet", "Sheet Score"],
                      ["piano", "Piano Roll"],
                    ].map(([value, label]) => (
                      <button
                        aria-pressed={sheetView === value}
                        className={sheetView === value ? "active" : ""}
                        disabled={value === "sheet" && !uploadedScore.sheet_musicxml}
                        key={value}
                        onClick={() => setSheetView(value)}
                        type="button"
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                )}
              </div>
              <div className="visual-panel">
                {uploaded && sheetView === "sheet" ? (
                  <MidiSheetCanvas
                    score={uploadedScore}
                    selectedStep={selectedStep}
                    zoom={sheetZoom}
                    onZoomChange={setSheetZoom}
                  />
                ) : (
                  <PianoRoll
                    changedSteps={uploadedScore?.changed_steps}
                    diffSteps={uploaded ? [] : diffSteps}
                    onSelectStep={selectAndSeek}
                    originalBeats={uploaded ? originalBeats : []}
                    playingStep={uploaded ? null : playing ? selectedStep : null}
                    noteEvents={uploaded ? noteEvents : []}
                    totalDurationSec={totalDurationSec}
                    playbackSec={playbackSec}
                    audioVersion={magnifyPhase || audioVersion}
                    selectedStep={selectedStep}
                    playbackActive={notePlaybackActive}
                    trace={uploaded ? repairedBeats : trace}
                    voiceNames={uploadedScore?.voice_names}
                    onSeek={handleSeek}
                  />
                )}
              </div>
            </section>
            {!uploaded && <section className="canvas-panel">
              <div className="panel-heading">
                <h3>{uploaded ? "Audit confidence and flagged beats" : "AI Uncertainty and Rule Strictness"}</h3>
                <p>{uploaded ? "Coral marks rule slips or critical issues; amber marks musical liberties." : "Amber markers show adapted or different beats."}</p>
              </div>
              <div className="visual-panel">
                <UncertaintyChart
                  auditCards={uploadedScore?.audit_cards || []}
                  onSelectStep={selectAndSeek}
                  selectedStep={selectedStep}
                  tau={activeRun?.adaptive_tau ?? 0.6455}
                  trace={trace}
                />
                <div className="chart-legend">
                  {uploaded ? (
                    <>
                      <span className="legend-key"><span className="legend-dot liberty" />Natural musical liberty</span>
                      <span className="legend-key"><span className="legend-dot flagged" />Rule slip / critical issue</span>
                    </>
                  ) : (
                    <>
                      <span className="legend-key"><span className="legend-swatch" />AI Uncertainty (%)</span>
                      <span className="legend-key"><span className="legend-swatch amber" />Rule Strictness</span>
                      <span className="legend-key"><span className="legend-swatch" style={{ background: "var(--accent-primary)" }} />Caution Limit</span>
                    </>
                  )}
                </div>
              </div>
            </section>}
          </>
        )}
        {uploaded && sheetView === "confidence" && (
          <section className="canvas-panel studio-confidence-panel">
            <div className="visual-panel">
              <UncertaintyChart
                auditCards={uploadedScore?.audit_cards || []}
                onSelectStep={selectAndSeek}
                selectedStep={selectedStep}
                tau={activeRun?.adaptive_tau ?? 0.6455}
                trace={trace}
              />
            </div>
          </section>
        )}
        {!uploaded && tab === "solver" && (
          <DpInspector
            benchmarks={benchmarks}
            onSelectStep={selectAndSeek}
            result={activeRun}
            selectedStep={selectedStep}
          />
        )}
      </div>
        </main>
        <aside className="studio-inspector" aria-label="Score inspector">
            <section className="studio-inspector-section studio-playback-section">
              <h3>Playback</h3>
              <AudioTransport
                ref={transportRef}
                audioVersion={audioVersion}
                bpm={bpm}
                diffVoicesByStep={diffVoicesByStep}
                focusStep={Number(selectedIssue?.step ?? selectedStep)}
                issueWindow={issueWindow}
                loopIssueRequest={issueLoopRequest}
                magnifyIssueRequest={magnifyIssueRequest}
                magnifyPhase={magnifyPhase}
                mutedVoices={mutedVoices}
                noteEvents={noteEvents}
                onAudioVersionChange={onAudioVersionChange}
                onBeatChange={onSelectStep}
                onMagnifyRequestHandled={onMagnifyRequestHandled}
                onMagnifyPhaseChange={onMagnifyPhaseChange}
                onMagnifyStart={onMagnifyStart}
                onPlaybackStateChange={handlePlaybackState}
                onPlaybackTime={(seconds) => {
                  setPlayhead(seconds, true);
                  setPlaybackSec(seconds);
                  const step = stepAtSeconds(seconds);
                  if (step !== null) onSelectStep?.(step);
                }}
                resetKey={uploadedScore?.score_id || activeRun?.preset?.id || "preset-run"}
                soloVoices={soloVoices}
                totalDurationSec={totalDurationSec}
                trace={trace}
                studio
              />
              {!uploaded && comparison && (
                <div className="studio-track-switch">
                  <button className={activeTrack === "strict" ? "active" : ""} onClick={() => onTrackChange("strict")} type="button">Strict</button>
                  <button className={activeTrack === "adaptive" ? "active" : ""} onClick={() => onTrackChange("adaptive")} type="button">CASCADe</button>
                </div>
              )}
            </section>
            <section className="studio-inspector-section">
              <h3>Score & Tempo</h3>
              <div className="studio-stat-grid">
                <span>{uploadedScore?.measure_count || Math.ceil(trace.length / 4)} bars</span>
                <span>♩ = {uploadedScore?.tempo_bpm || bpm}</span>
                <span>{uploadedScore?.key_signature || "—"}</span>
              </div>
            </section>
            {uploaded && (
              <section className="studio-inspector-section">
                <h3>Bar & Defect Map</h3>
                <div className="studio-bar-grid">
                  {(uploadedScore.flagged_measures || []).map((flag) => (
                    <button
                      className={Number(selectedStep) === Number(flag.step) ? "active" : ""}
                      key={flag.step}
                      onClick={() => selectAndSeek(flag.step)}
                      type="button"
                    >
                      M{flag.measure}·B{Number.isFinite(flag.beat) ? flag.beat : Number(flag.step) + 1}
                    </button>
                  ))}
                  {!uploadedScore.flagged_measures?.length && <span className="small-note">No defective bars</span>}
                </div>
              </section>
            )}
            <section className="studio-inspector-section">
                <h3>Voices & Parts</h3>
                <p className="studio-inspector-help">Isolate or silence individual voices during playback.</p>
                {(uploadedScore?.voice_names || Object.keys(trace[0]?.chord || {})).map((voice, voiceIndex) => {
                  const muted = mutedVoices.has(voice);
                  const solo = soloVoices.has(voice);
                  return (
                    <div className="studio-voice-row" key={voice}>
                      <span className="studio-voice-name">
                        <i style={{ background: ["#8AB4F8", "#81C995", "#FDD663", "#F28B82"][voiceIndex % 4] }} />
                        {(ENSEMBLE_VOICE_LABELS[ensembleProfile] || VOICE_LABELS)[voice] || VOICE_LABELS[voice] || voice}
                      </span>
                      <button
                        title={solo ? "Deselect Solo first to enable Mute" : "Silence this voice"}
                        aria-label={`Mute ${VOICE_LABELS[voice] || voice}`}
                        aria-pressed={muted}
                        aria-disabled={solo ? "true" : "false"}
                        className={muted ? "active" : ""}
                        disabled={solo}
                        onClick={() => toggleMute(voice)}
                        type="button"
                      >
                        Mute
                      </button>
                      <button
                        title={muted ? "Deselect Mute first to enable Solo" : "Play only this voice"}
                        aria-label={`Solo ${VOICE_LABELS[voice] || voice}`}
                        aria-pressed={solo}
                        aria-disabled={muted ? "true" : "false"}
                        className={solo ? "active" : ""}
                        disabled={muted}
                        onClick={() => toggleSolo(voice)}
                        type="button"
                      >
                        Solo
                      </button>
                    </div>
                  );
                })}
              </section>
            
            {uploaded && selectedIssue && (
              <section className="studio-inspector-section">
                <h3>Selected Defect</h3>
                <p>{selectedIssue.note_name || "Flagged beat"} · {selectedIssue.voice || ""}</p>
              </section>
            )}
            {uploaded && (
              <section className="studio-inspector-section beat-inspector" aria-label="Selected beat">
                <h3>Musical Reading</h3>
                {selectedExplanation ? (
                  <>
                    <span className="loc-pill">{selectedExplanation.location}</span>
                    <ExplanationFacts explanation={selectedExplanation} />
                    <p className="musical-prose"><MusicalText text={selectedExplanation.musician_summary} /></p>
                    {diagnostics && <DiagnosticsBlock diagnostics={selectedExplanation.research_diagnostics} />}
                  </>
                ) : (
                  <p className="studio-inspector-help">
                    Select a flagged beat to read what changed and why, in musical terms.
                  </p>
                )}
              </section>
            )}
            {uploaded && taste && taste.decision_count >= 3 && (
              <footer className="taste-footer">
                <span>
                  Taste profile: {taste.calibrated ? taste.summary : `still learning (${taste.decision_count} choices)`}
                </span>
                <button
                  onClick={() => resetPreferences().then(setTaste).catch(() => setTaste(null))}
                  type="button"
                >
                  Reset
                </button>
              </footer>
            )}
        </aside>
      </div>
      <div className="visually-hidden" aria-live="polite">
        {trace.length ? `Beat ${selectedStep + 1} of ${trace.length} selected` : "No passage loaded"}
      </div>
    </div>
  );
}
