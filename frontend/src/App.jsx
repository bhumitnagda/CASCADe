import { useCallback, useEffect, useRef, useState } from "react";
import {
  AudioLines,
  ChevronDown,
  ExternalLink,
  PanelLeftClose,
  Sparkles,
} from "lucide-react";
import {
  askAboutSequence,
  auditUploadedScore,
  compareSequences,
  getUploadedScore,
  generateSequence,
  loadAblationData as fetchAblationData,
  loadWorkspaceData,
  uploadScore,
} from "./api/cascadeApi.js";
import { createSatbPlayer } from "./audio/satbPlayer.js";
import AblationLab from "./components/AblationLab.jsx";
import CanvasDrawer from "./components/CanvasDrawer.jsx";
import ChatThread from "./components/ChatThread.jsx";
import PromptComposer from "./components/PromptComposer.jsx";
import Sidebar from "./components/Sidebar.jsx";
import TraceChat from "./components/TraceChat.jsx";

const STARTER_PROMPTS = [
  "Harmonize Bach BWV 2.6 with CASCADe",
  "Compare Strict vs CASCADe audio differences",
  "Inspect why Beat 6 relaxed a soft rule",
  "Show 50-chorale ablation & Pareto results",
];
const MODE_LABELS = {
  adaptive: "CASCADe",
  strict: "Strict Guardrails",
  fixed_soft: "Fixed Soft Guardrails",
  scheduled: "Scheduled Guardrails",
  always_relaxed: "Always-Relaxed",
};
const MODE_SHORT_LABELS = {
  adaptive: "CASCADe",
  strict: "Strict",
  fixed_soft: "Fixed Soft",
  scheduled: "Scheduled",
  always_relaxed: "Always-Relaxed",
};
const CAPTION = "CASCADe locks hard SATB invariants while adaptively modulating soft counterpoint penalties via margin uncertainty.";
const RECENT_SESSIONS_KEY = "cascade.recent-sessions.v1";
const CURRENT_SESSION_KEY = "cascade.current-session.v1";
const MAX_RECENT_SESSIONS = 8;

function uniqueSessionTitle(title, sessions, exceptId) {
  const baseTitle = title.trim() || "Untitled session";
  const normalizedTitles = new Set(
    sessions
      .filter((session) => session.id !== exceptId)
      .map((session) => session.title.trim().toLowerCase()),
  );
  if (!normalizedTitles.has(baseTitle.toLowerCase())) return baseTitle;
  for (let suffix = 2; ; suffix += 1) {
    const candidate = `${baseTitle} (${suffix})`;
    if (!normalizedTitles.has(candidate.toLowerCase())) return candidate;
  }
}

function readRecentSessions() {
  try {
    const saved = window.localStorage.getItem(RECENT_SESSIONS_KEY);
    if (!saved) return [];
    const sessions = JSON.parse(saved);
    if (!Array.isArray(sessions)) throw new Error("Saved recent sessions are not a list.");
    const validSessions = sessions
      .filter((session) => (
        typeof session?.id === "string"
        && typeof session.title === "string"
        && (
          (Array.isArray(session.messages) && session.messages.length > 0)
          || (Array.isArray(session.run?.trace) && session.run.trace.length > 0)
          || Boolean(session.uploadedScore?.score_id)
        )
      ))
      .slice(0, MAX_RECENT_SESSIONS);
    const restoredSessions = validSessions.reduce((saved, session) => {
      saved.push({
        ...session,
        title: uniqueSessionTitle(session.title, saved),
      });
      return saved;
    }, []);
    const currentSessionId = window.localStorage.getItem(CURRENT_SESSION_KEY);
    const currentSessionIndex = restoredSessions.findIndex(
      (session) => session.id === currentSessionId,
    );
    if (currentSessionIndex <= 0) return restoredSessions;
    return [
      restoredSessions[currentSessionIndex],
      ...restoredSessions.filter((_, index) => index !== currentSessionIndex),
    ];

  } catch (storageError) {
    console.error("Could not load recent CASCADe sessions.", storageError);
    return [];
  }
}

function readCurrentSessionId() {
  try {
    return window.localStorage.getItem(CURRENT_SESSION_KEY);
  } catch (storageError) {
    console.error("Could not load the active CASCADe session.", storageError);
    return null;
  }
}

function makeId() {
  return globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function modeFromPrompt(prompt, fallback) {
  const text = prompt.toLowerCase();
  if (text.includes("always-relaxed") || text.includes("always relaxed")) return "always_relaxed";
  if (text.includes("fixed soft") || text.includes("constant penalty")) return "fixed_soft";
  if (text.includes("scheduled") || text.includes("beat timer")) return "scheduled";
  if (text.includes("strict")) return "strict";
  if (text.includes("adaptive")) return "adaptive";
  return fallback;
}

function isQuestionAboutCurrentResult(prompt) {
  return /why|explain|where was|least sure|uncertain|how many|blocked|bad chords|invalid chords/i.test(prompt);
}

function isAblationRequest(prompt) {
  return /ablation|pareto|50[\s-]*chorale|benchmark results/i.test(prompt);
}

function isComparisonRequest(prompt) {
  return /compare|strict vs|differences|a\/b/i.test(prompt);
}

function isGenerationRequest(prompt) {
  return /harmonize|generate|create|make a passage/i.test(prompt);
}

function isAffirmative(prompt) {
  return /^(?:yes|yeah|yep|sure|go ahead|do it|proceed|confirm|please do|let's do it|start|generate|compare)(?:[.!?,\s]|$)/i.test(prompt);
}

function isNegative(prompt) {
  return /^(?:no|nope|cancel|not now|stop|don't|do not)(?:[.!?,\s]|$)/i.test(prompt);
}

function midiPitchName(value) {
  const midi = Number(value);
  if (!Number.isFinite(midi)) return "unknown pitch";
  const names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  return `${names[((midi % 12) + 12) % 12]}${Math.floor(midi / 12) - 1}`;
}

function describeUploadedCard(score, card) {
  const step = Number(card.step);
  const events = (score.note_events || []).filter(
    (event) => event.is_flagged && Number(event.step) === step,
  );
  const voices = [
    ...(card.offending_voices || []),
    ...(card.changed_voices || []).map((change) => (
      typeof change === "string" ? change : change.voice
    )),
    ...events.map((event) => event.voice),
  ].filter((voice, index, list) => voice && list.indexOf(voice) === index);
  const notes = voices.map((voice) => {
    const event = events.find((item) => item.voice === voice);
    const original = card.original_notes?.[voice]
      || event?.note_name
      || midiPitchName(event?.midi);
    const repaired = card.repaired_notes?.[voice]
      || event?.suggested_note_name;
    if (repaired && repaired !== original) {
      return `${voice} ${original} → ${repaired}${card.accepted ? " (applied)" : " (suggested)"}`;
    }
    return `${voice} ${original}`;
  });
  const location = `Beat ${step + 1} (Measure ${card.measure ?? "—"}, beat ${card.beat ?? "—"})`;
  const detail = notes.length ? ` ${notes.join("; ")}.` : "";
  const reason = card.explanation || card.rules_triggered?.join(", ") || "Flagged for review.";
  return `${location}.${detail} ${reason}`;
}

function answerUploadedScoreQuestion(score, question) {
  const flaggedCards = (score.audit_cards || [])
    .filter((card) => ["rule_slip", "critical_error"].includes(card.quadrant))
    .sort((left, right) => Number(left.step) - Number(right.step));
  const requestedBeat = question.match(/\b(?:beat|step)\s*(\d+)\b/i);
  if (requestedBeat) {
    const beatNumber = Number(requestedBeat[1]);
    const step = beatNumber - 1;
    if (step < 0 || step >= Number(score.num_beats || 0)) {
      return {
        answer: `${score.title || "This score"} has ${score.num_beats || 0} beats; Beat ${beatNumber} is outside that range.`,
        focus_step: null,
      };
    }
    const flaggedCard = flaggedCards.find((card) => Number(card.step) === step);
    if (flaggedCard) {
      return { answer: describeUploadedCard(score, flaggedCard), focus_step: step };
    }
    const beat = (score.active_beats || []).find((item) => Number(item.step) === step)
      || score.active_beats?.[step]
      || score.original_beats?.[step];
    const location = beat
      ? `Measure ${beat.measure ?? "—"}, beat ${beat.beat ?? "—"}`
      : "location unavailable";
    const status = beat?.quadrant === "expressive_liberty"
      ? "a natural musical liberty"
      : "not flagged as a defect";
    const notes = Object.entries(beat?.chord || {})
      .map(([voice, midi]) => `${voice} ${midiPitchName(midi)}`)
      .join("; ");
    return {
      answer: `Beat ${beatNumber} (${location}) is ${status}.${notes ? ` Notes: ${notes}.` : ""}`,
      focus_step: step,
    };
  }

  if (/\b(highlight|defect|error|issue|flag|wrong|fix|note|show)\w*\b/i.test(question)) {
    if (!flaggedCards.length) {
      return {
        answer: `No rule-slip or critical-error beats are flagged in ${score.title || "this score"}.`,
        focus_step: null,
      };
    }
    const shown = flaggedCards.slice(0, 5);
    const extraCount = flaggedCards.length - shown.length;
    const suffix = extraCount > 0 ? ` There are ${extraCount} more flagged beats.` : "";
    return {
      answer: `Flagged beat${flaggedCards.length === 1 ? "" : "s"}: ${shown
        .map((card) => describeUploadedCard(score, card))
        .join(" ") }${suffix}`,
      focus_step: Number(flaggedCards[0].step),
    };
  }

  if (/least sure|uncertain|uncertainty|confidence/i.test(question)) {
    const beats = score.original_beats || score.active_beats || [];
    if (beats.length) {
      const peak = beats.reduce((best, beat, index) => (
        Number(beat.uncertainty || 0) > Number(beats[best]?.uncertainty || 0)
          ? index
          : best
      ), 0);
      const beat = beats[peak];
      return {
        answer: `The analysis was least certain at Beat ${Number(beat.step ?? peak) + 1} (Measure ${beat.measure ?? "—"}, beat ${beat.beat ?? "—"}).`,
        focus_step: Number(beat.step ?? peak),
      };
    }
  }

  const summary = score.summary || {};
  const flaggedCount = flaggedCards.length;
  return {
    answer: `${score.title || "This score"} has ${score.num_beats || 0} beats, with ${flaggedCount} flagged ${flaggedCount === 1 ? "beat" : "beats"}, ${Number(summary.expressive_liberties || 0)} natural musical liberties, and ${Number(summary.clean_beats || 0)} clean beats. Ask about a specific beat or the highlighted note for its details.`,
    focus_step: null,
  };
}

function validateAblationData(data) {
  const aggregates = data?.ablation_summary?.mode_aggregates || {};
  const requiredModes = ["always_relaxed", "strict", "fixed_soft", "scheduled", "adaptive"];
  const missingModes = requiredModes.filter((mode) => (
    !aggregates[mode] || Number(aggregates[mode].num_chorales) !== 50
  ));
  if (missingModes.length) {
    throw new Error(`Benchmark data must include 50-chorale metrics for: ${missingModes.join(", ")}.`);
  }
  if (!Array.isArray(data.pareto_sweep) || !data.pareto_sweep.length) {
    throw new Error("The benchmark response did not include Pareto sweep points.");
  }
  return data;
}

export default function App() {
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [activeView, setActiveView] = useState("workspace");
  const [canvasOpen, setCanvasOpen] = useState(false);
  const [canvasTab, setCanvasTab] = useState("music");
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [presets, setPresets] = useState([]);
  const [modes, setModes] = useState([]);
  const [benchmarks, setBenchmarks] = useState(null);
  const [presetId, setPresetId] = useState("");
  const [mode, setMode] = useState("adaptive");
  const [sourceMode, setSourceMode] = useState("preset");
  const [uploadedScore, setUploadedScore] = useState(null);
  const [uploadedScoresById, setUploadedScoresById] = useState({});
  const [fidelityGamma, setFidelityGamma] = useState(1.5);
  const [audioVersion, setAudioVersion] = useState("fixed");
  const [nextGenerationMode, setNextGenerationMode] = useState("adaptive");
  const [loadingPresetId, setLoadingPresetId] = useState(null);
  const [issueLoopRequest, setIssueLoopRequest] = useState(0);
  const [magnifyIssueRequest, setMagnifyIssueRequest] = useState(0);
  const [handledMagnifyIssueRequest, setHandledMagnifyIssueRequest] = useState(0);
  const [magnifyPhase, setMagnifyPhase] = useState(null);
  const [magnifyStep, setMagnifyStep] = useState(null);
  const [scoreUploading, setScoreUploading] = useState(false);
  const [generationType] = useState("teacher_forced");
  const [numSteps] = useState(16);
  const [adaptiveTau, setAdaptiveTau] = useState(0.6455);
  const [penaltyWeight, setPenaltyWeight] = useState(0.12);
  const [result, setResult] = useState(null);
  const [comparison, setComparison] = useState(null);
  const [ablationData, setAblationData] = useState(null);
  const [ablationLoading, setAblationLoading] = useState(false);
  const [ablationError, setAblationError] = useState("");
  const [activeTrack, setActiveTrack] = useState("adaptive");
  const [selectedStep, setSelectedStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [bpm, setBpm] = useState(92);
  const [apiStatus, setApiStatus] = useState("checking");
  const [workspaceLoading, setWorkspaceLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [comparing, setComparing] = useState(false);
  const [pendingAction, setPendingAction] = useState(null);
  const [recentSessions, setRecentSessions] = useState(readRecentSessions);
  const [activeSessionId, setActiveSessionId] = useState(readCurrentSessionId);
  const [error, setError] = useState("");
  const fidelityGammaTimerRef = useRef(null);
  const playerRef = useRef(null);
  const ablationRequestRef = useRef(null);
  const uploadedScoresByIdRef = useRef({});
  const activeSessionIdRef = useRef(activeSessionId);
  const restoredInitialSessionRef = useRef(false);
  const restoredSessionRef = useRef(false);
  const activeRun = comparison?.[activeTrack] || result;
  activeSessionIdRef.current = activeSessionId;

  if (!playerRef.current) {
    playerRef.current = createSatbPlayer({
      onBeatChange: setSelectedStep,
      onPlayingChange: setPlaying,
      onError: (playbackError) => setError(`Audio playback failed: ${playbackError.message}`),
    });
  }

  useEffect(() => {
    let active = true;
    loadWorkspaceData()
      .then((data) => {
        if (!active) return;
        setPresets(data.presets);
        setModes(data.modes);
        setBenchmarks(data.benchmarks);
        if (data.source === "api") {
          try {
            setAblationData(validateAblationData(data.benchmarks));
          } catch (validationError) {
            setAblationError(validationError.message);
          }
        }
        if (!restoredSessionRef.current) setPresetId(data.presets[0]?.id || "");
        setAdaptiveTau(data.defaults.adaptiveTau);
        setPenaltyWeight(data.defaults.penaltyWeight);
        setApiStatus(data.source);
      })
      .catch((loadError) => {
        if (!active) return;
        setError(loadError.message);
        setApiStatus("error");
      })
      .finally(() => {
        if (active) setWorkspaceLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    try {
      window.localStorage.setItem(RECENT_SESSIONS_KEY, JSON.stringify(recentSessions));
    } catch (storageError) {
      setError(`Could not save recent sessions: ${storageError.message}`);
    }
  }, [recentSessions]);

  useEffect(() => {
    try {
      if (activeSessionId) {
        window.localStorage.setItem(CURRENT_SESSION_KEY, activeSessionId);
      } else {
        window.localStorage.removeItem(CURRENT_SESSION_KEY);
      }
    } catch (storageError) {
      setError(`Could not save the active session: ${storageError.message}`);
    }
  }, [activeSessionId]);

  useEffect(() => {
    if (!activeSessionId || !messages.length) return;
    const firstUserMessage = messages.find((message) => message.role === "user");
    const firstUserText = firstUserMessage?.text || "";
    const title = uploadedScore?.title
      || (firstUserText.startsWith("Open ") ? firstUserText.slice(5) : firstUserText)
      || "Untitled session";
    setRecentSessions((current) => {
      const existing = current.find((session) => session.id === activeSessionId);
      const savedSession = {
        ...(existing || {}),
        id: activeSessionId,
        title: existing?.title || uniqueSessionTitle(title, current, activeSessionId),
        prompt: existing?.prompt || firstUserText || title,
        messages,
        sourceMode,
        mode,
        presetId,
        source: apiStatus,
        createdAt: existing?.createdAt || Date.now(),
        updatedAt: Date.now(),
        run: null,
        comparison: null,
        uploadedScore: null,
      };
      const existingIndex = current.findIndex((session) => session.id === activeSessionId);
      if (existingIndex < 0) {
        return [savedSession, ...current].slice(0, MAX_RECENT_SESSIONS);
      }
      return current.map((session, index) => (
        index === existingIndex ? savedSession : session
      ));
    });
  }, [activeSessionId, apiStatus, messages, mode, presetId, sourceMode, uploadedScore?.title]);

  useEffect(() => {
    playerRef.current?.setBpm(bpm);
  }, [bpm]);

  useEffect(() => () => playerRef.current?.dispose(), []);
  useEffect(() => () => {
    if (fidelityGammaTimerRef.current !== null) {
      window.clearTimeout(fidelityGammaTimerRef.current);
    }
  }, []);

  const appendMessage = useCallback((message) => {
    setMessages((current) => [...current, { ...message, id: message.id || makeId() }]);
  }, []);

  const cacheUploadedScore = useCallback((score) => {
    if (!score?.score_id) return;
    uploadedScoresByIdRef.current = {
      ...uploadedScoresByIdRef.current,
      [score.score_id]: score,
    };
    setUploadedScoresById((current) => (
      current[score.score_id] === score
        ? current
        : { ...current, [score.score_id]: score }
    ));
  }, []);

  const loadAblationBenchmarks = useCallback((force = false) => {
    if (ablationData && !force) return Promise.resolve(ablationData);
    if (ablationRequestRef.current) return ablationRequestRef.current;
    setAblationLoading(true);
    setAblationError("");
    const request = fetchAblationData()
        .then((payload) => {
          const validData = validateAblationData(payload);
          setAblationData(validData);
          setBenchmarks(validData);
          setApiStatus("api");
          return validData;
        })
        .catch((loadError) => {
          setAblationError(loadError.message || "Could not load benchmark data.");
          return null;
        })
        .finally(() => {
          if (ablationRequestRef.current === request) {
            ablationRequestRef.current = null;
            setAblationLoading(false);
          }
        });
    ablationRequestRef.current = request;
    return request;
  }, [ablationData]);

  const loadUploadedScoreById = useCallback(async (scoreId) => {
    const cached = uploadedScoresById[scoreId]
      || uploadedScoresByIdRef.current[scoreId];
    if (cached) return cached;
    const score = await getUploadedScore(scoreId);
    cacheUploadedScore(score);
    return score;
  }, [cacheUploadedScore, uploadedScoresById]);

  const startNewSession = useCallback(() => {
    const sessionId = makeId();
    setActiveView("workspace");
    activeSessionIdRef.current = sessionId;
    setActiveSessionId(sessionId);
    playerRef.current?.pause();
    playerRef.current?.setTrace([]);
    setMessages([]);
    setResult(null);
    setComparison(null);
    setUploadedScore(null);
    setSourceMode("preset");
    setMagnifyPhase(null);
    setMagnifyStep(null);
    setNextGenerationMode("adaptive");
    setSelectedStep(0);
    setActiveTrack("adaptive");
    setPendingAction(null);
    setInput("");
    setError("");
    setCanvasOpen(false);
    setCanvasTab("music");
  }, []);

  const renameRecentSession = useCallback((sessionId, title) => {
    if (recentSessions.some((session) => (
      session.id !== sessionId
      && session.title.trim().toLowerCase() === title.trim().toLowerCase()
    ))) return false;
    setRecentSessions((current) => current.map((session) => (
      session.id === sessionId ? { ...session, title } : session
    )));
    return true;
  }, [recentSessions]);

  const deleteRecentSession = useCallback((sessionId) => {
    setRecentSessions((current) => current.filter((session) => session.id !== sessionId));
    if (activeSessionIdRef.current === sessionId) startNewSession();
  }, [startNewSession]);

  const setTrack = useCallback((track) => {
    setActiveTrack(track);
    const nextRun = comparison?.[track] || result;
    if (nextRun?.trace) playerRef.current?.setTrace(nextRun.trace);
  }, [comparison, result]);

  const selectBeat = useCallback((index) => {
    const length = sourceMode === "uploaded"
      ? uploadedScore?.active_beats?.length || 0
      : activeRun?.trace?.length || 0;
    if (!length) return;
    const next = Math.max(0, Math.min(length - 1, Number(index) || 0));
    setSelectedStep(next);
    if (sourceMode !== "uploaded") playerRef.current?.seek(next);
  }, [activeRun, sourceMode, uploadedScore]);

  const jumpToUploadedBeat = useCallback((step) => {
    selectBeat(step);
    setCanvasTab("music");
    setSidebarCollapsed(true);
    setCanvasOpen(true);
  }, [selectBeat]);

  const activateUploadedScore = useCallback((score) => {
    if (!score?.score_id) return;
    cacheUploadedScore(score);
    setActiveView("workspace");
    playerRef.current?.pause();
    setMagnifyPhase(null);
    setMagnifyStep(null);
    setUploadedScore(score);
    setResult(null);
    setComparison(null);
    setSourceMode("uploaded");
    setMode(score.mode || "adaptive");
    setFidelityGamma(Number(score.fidelity_gamma ?? 1.5));
    setAudioVersion("fixed");
    setSelectedStep(Number(score.changed_steps?.[0] ?? 0));
    setBpm(Number(score.tempo_bpm) > 0 ? Number(score.tempo_bpm) : 92);
    setSidebarCollapsed(true);
    setCanvasOpen(true);
    setCanvasTab("music");
    setError("");
  }, [cacheUploadedScore]);

  const openUploadedScoreById = useCallback(async (scoreId, legacyScore = null) => {
    if (!scoreId) return;
    setBusy(true);
    setError("");
    try {
      const score = legacyScore?.score_id === scoreId
        ? legacyScore
        : await loadUploadedScoreById(scoreId);
      activateUploadedScore(score);
    } catch (requestError) {
      setError(`Could not reopen the uploaded score: ${requestError.message}`);
    } finally {
      setBusy(false);
    }
  }, [activateUploadedScore, loadUploadedScoreById]);

  const handleScoreUploaded = useCallback(async (file) => {
    if (!file) return;
    setScoreUploading(true);
    setBusy(true);
    setError("");
    appendMessage({ role: "user", text: `Audit ${file.name}` });
    try {
      const score = await uploadScore(file, {
        mode: mode || "adaptive",
        fidelityGamma,
      });
      activateUploadedScore(score);
      appendMessage({
        role: "assistant",
        text: `The score audit is ready. ${score.run_narrative}`,
        scoreId: score.score_id,
        scoreTitle: score.title,
        scoreSummary: {
          sourceFormat: score.source_format,
          voiceCount: score.voice_names?.length || 0,
          beatCount: score.num_beats || 0,
          summary: score.summary || {},
          runNarrative: score.run_narrative,
        },
      });
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
      setScoreUploading(false);
    }
  }, [activateUploadedScore, appendMessage, fidelityGamma, mode]);

  const handleScoreUpdate = useCallback((updated) => {
    if (!updated?.score_id) return;
    cacheUploadedScore(updated);
    setUploadedScore(updated);
  }, [cacheUploadedScore]);

  const applyUploadedAudit = useCallback(async (updates) => {
    if (!uploadedScore?.score_id) return;
    if (fidelityGammaTimerRef.current !== null) {
      window.clearTimeout(fidelityGammaTimerRef.current);
      fidelityGammaTimerRef.current = null;
    }
    setBusy(true);
    setError("");
    try {
      const updated = await auditUploadedScore({
        scoreId: uploadedScore.score_id,
        ...updates,
      });
      cacheUploadedScore(updated);
      setUploadedScore(updated);
      setMessages((current) => current.map((message) => (
        message.scoreId === updated.score_id
          || message.score?.score_id === updated.score_id
          ? {
            ...message,
            scoreTitle: updated.title,
            scoreSummary: {
              sourceFormat: updated.source_format,
              voiceCount: updated.voice_names?.length || 0,
              beatCount: updated.num_beats || 0,
              summary: updated.summary || {},
              runNarrative: updated.run_narrative,
            },
          }
          : message
      )));
      setMode(updated.mode || mode);
      setFidelityGamma(Number(updated.fidelity_gamma ?? fidelityGamma));
      setSelectedStep((step) => Math.min(step, Math.max(0, updated.num_beats - 1)));
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  }, [cacheUploadedScore, fidelityGamma, mode, uploadedScore]);

  const updateUploadedGamma = useCallback((value) => {
    setFidelityGamma(value);
    if (fidelityGammaTimerRef.current !== null) {
      window.clearTimeout(fidelityGammaTimerRef.current);
    }
    fidelityGammaTimerRef.current = window.setTimeout(() => {
      fidelityGammaTimerRef.current = null;
      void applyUploadedAudit({ fidelityGamma: value });
    }, 400);
  }, [applyUploadedAudit]);

  const askAboutUploadedScore = useCallback(async (question) => {
    if (!uploadedScore) return;
    const response = answerUploadedScoreQuestion(uploadedScore, question);
    if (response.focus_step != null) {
      jumpToUploadedBeat(response.focus_step);
    }
    return response;
  }, [jumpToUploadedBeat, uploadedScore]);

  const askFromStudio = useCallback(async (question) => {
    const prompt = String(question || "").trim();
    if (!prompt || busy) return;
    appendMessage({ role: "user", text: prompt });
    setBusy(true);
    try {
      const response = await askAboutUploadedScore(prompt);
      if (response?.answer) appendMessage({ role: "assistant", text: response.answer });
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  }, [appendMessage, askAboutUploadedScore, busy]);

  const togglePlayback = useCallback(() => {
    if (playerRef.current?.getPlaying()) {
      playerRef.current.pause();
    } else {
      playerRef.current?.start()
        .catch((playbackError) => {
          setError(`Audio playback failed: ${playbackError.message}`);
        });
    }
  }, []);

  const jumpToDifference = useCallback((requestedIndex) => {
    const differences = comparison?.diff_steps || [];
    if (!differences.length) return;
    const next = Number.isInteger(requestedIndex)
      ? requestedIndex
      : differences.find((step) => step > selectedStep) ?? differences[0];
    selectBeat(next);
  }, [comparison, selectBeat, selectedStep]);

  const runComparison = useCallback(async (params, userText) => {
    setComparing(true);
    setBusy(true);
    setError("");
    try {
      const { data, source } = await compareSequences(params);
      if (!data.adaptive?.trace || !data.strict?.trace) {
        throw new Error("The comparison response did not include both generated tracks.");
      }
      const firstDifference = data.diff_steps?.[0] ?? 0;
      setComparison(data);
      setResult(data.adaptive);
      setMode("adaptive");
      setActiveTrack("adaptive");
      setSelectedStep(firstDifference);
      playerRef.current?.setTrace(data.adaptive.trace);
      playerRef.current?.seek(firstDifference);
      if (source === "demo") setApiStatus("demo");
      appendMessage({
        role: "assistant",
        source,
        run: data.adaptive,
        comparison: data,
      });
      if (userText) setInput("");
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
      setComparing(false);
    }
  }, [appendMessage]);

  const openAblation = useCallback(() => {
    setActiveView("ablation");
    setCanvasOpen(false);
    setPendingAction(null);
    setInput("");
    setError("");
    playerRef.current?.pause();
    if (!ablationData) void loadAblationBenchmarks();
  }, [ablationData, loadAblationBenchmarks]);

  const runPrompt = useCallback(async (rawPrompt, options = {}) => {
    let prompt = rawPrompt.trim();
    let requestOptions = options;
    if (!prompt) return;
    if (requestOptions.ablation || isAblationRequest(prompt)) {
      setInput("");
      openAblation();
      return;
    }
    if (busy || workspaceLoading || !presetId) return;
    setInput("");
    setError("");
    appendMessage({ role: "user", text: prompt });

    if (pendingAction && !options.confirmedAction) {
      if (isAffirmative(prompt)) {
        requestOptions = { confirmedAction: pendingAction };
        prompt = pendingAction.prompt;
        setPendingAction(null);
      } else if (isNegative(prompt)) {
        setPendingAction(null);
        appendMessage({ role: "assistant", text: "Okay, I won't start it." });
        return;
      } else {
        setPendingAction(null);
        appendMessage({ role: "assistant", text: "I canceled the pending request and will handle your new message instead." });
      }
    }

    const compare = requestOptions.compare
      || requestOptions.confirmedAction?.kind === "compare"
      || isComparisonRequest(prompt);
    const nextMode = requestOptions.mode || modeFromPrompt(prompt, nextGenerationMode);
    if (compare) {
      const action = requestOptions.confirmedAction;
      if (!action) {
        const params = {
          presetId,
          mode: "adaptive",
          generationType,
          numSteps,
          adaptiveTau,
          penaltyWeight,
        };
        setPendingAction({ kind: "compare", prompt, params });
        appendMessage({
          role: "assistant",
          text: "I can compare Strict and CASCADe for the selected chorale. Reply “Yes” to start or “No” to cancel.",
        });
        return;
      }
      setCanvasOpen(true);
      setCanvasTab("music");
      await runComparison(action.params, prompt);
      return;
    }

    const asksAboutRun = isQuestionAboutCurrentResult(prompt) && !isGenerationRequest(prompt);
    if (asksAboutRun) {
      if (!result) {
        appendMessage({
          role: "assistant",
          text: "There isn't a passage to explain yet. Ask me to generate one, and I'll confirm before starting.",
        });
        return;
      }
      setBusy(true);
      try {
        const { data, source } = await askAboutSequence({
          question: prompt,
          run: result,
          mode,
          adaptiveTau,
          penaltyWeight,
        });
        if (source === "demo") setApiStatus("demo");
        if (Number.isInteger(data.focus_step)) selectBeat(data.focus_step);
        appendMessage({ role: "assistant", source, text: data.answer || "I couldn't find an explanation for that question." });
      } catch (requestError) {
        setError(requestError.message);
      } finally {
        setBusy(false);
      }
      return;
    }

    const confirmedAction = requestOptions.confirmedAction;
    if (!confirmedAction && !isGenerationRequest(prompt)) {
      appendMessage({
        role: "assistant",
        text: "I can generate a passage, compare Strict and CASCADe, or answer a question about a generated run. What would you like to do?",
      });
      return;
    }
    if (!confirmedAction) {
      const params = {
        presetId,
        mode: nextMode,
        generationType,
        numSteps,
        adaptiveTau,
        penaltyWeight,
      };
      setPendingAction({ kind: "generate", prompt, params });
      appendMessage({
        role: "assistant",
        text: `I can generate this passage using ${MODE_LABELS[nextMode] || nextMode}. Reply “Yes” to start or “No” to cancel.`,
      });
      return;
    }

    setBusy(true);
    setComparison(null);
    setActiveTrack("adaptive");
    try {
      const { data, source } = await generateSequence(confirmedAction.params);
      if (!data.trace?.length) throw new Error("The generation response did not include any beats.");
      setMode(confirmedAction.params.mode);
      setResult(data);
      setNextGenerationMode("adaptive");
      const firstRelaxed = data.trace.findIndex((beat) => beat.soft_violations?.length);
      const firstInteresting = firstRelaxed >= 0
        ? firstRelaxed
        : Math.max(0, Math.min(data.trace.length - 1, Number(data.preset?.first_diff_step || 0)));
      setSelectedStep(firstInteresting);
      playerRef.current?.setTrace(data.trace);
      playerRef.current?.seek(firstInteresting);
      if (source === "demo") setApiStatus("demo");

      let answerText = "";
      let answerSource = source;
      if (isQuestionAboutCurrentResult(prompt)) {
        const answerResult = await askAboutSequence({
          question: prompt,
          run: data,
          mode: confirmedAction.params.mode,
          adaptiveTau: confirmedAction.params.adaptiveTau,
          penaltyWeight: confirmedAction.params.penaltyWeight,
        });
        answerText = answerResult.data.answer || "I couldn't find an explanation for that question.";
        answerSource = answerResult.source;
        if (answerResult.source === "demo") setApiStatus("demo");
        if (Number.isInteger(answerResult.data.focus_step)) {
          setSelectedStep(answerResult.data.focus_step);
          playerRef.current?.seek(answerResult.data.focus_step);
        }
      }
      appendMessage({
        role: "assistant",
        source: source === "demo" ? "demo" : "api",
        run: data,
      });
      if (answerText) appendMessage({ role: "assistant", source: answerSource, text: answerText });
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  }, [
    adaptiveTau,
    appendMessage,
    busy,
    generationType,
    mode,
    numSteps,
    pendingAction,
    penaltyWeight,
    presetId,
    result,
    runComparison,
    openAblation,
    selectBeat,
    workspaceLoading,
    nextGenerationMode,
  ]);

  const selectPresetAndGenerate = useCallback(async (nextPresetId) => {
    if (!nextPresetId || busy || workspaceLoading) return;
    const selectedPreset = presets.find((preset) => preset.id === nextPresetId);
    const prompt = `Open ${selectedPreset?.title || "the selected Bach benchmark"}`;
    setActiveView("workspace");
    setPresetId(nextPresetId);
    setSourceMode("preset");
    setUploadedScore(null);
    setMode(nextGenerationMode);
    setComparison(null);
    setResult(null);
    setActiveTrack("adaptive");
    setSelectedStep(0);
    setAudioVersion("fixed");
    setCanvasOpen(true);
    setCanvasTab("music");
    setPendingAction(null);
    setError("");
    setBusy(true);
    setLoadingPresetId(nextPresetId);
    playerRef.current?.pause();
    playerRef.current?.setTrace([]);
    appendMessage({ role: "user", text: prompt });
    const params = {
      presetId: nextPresetId,
      mode: nextGenerationMode,
      generationType,
      numSteps,
      adaptiveTau,
      penaltyWeight,
    };
    try {
      const { data, source } = await generateSequence(params);
      if (!data.trace?.length) {
        throw new Error("The generation response did not include any beats.");
      }
      setResult(data);
      const firstRelaxed = data.trace.findIndex((beat) => beat.soft_violations?.length);
      const focusStep = firstRelaxed >= 0
        ? firstRelaxed
        : Math.max(0, Math.min(data.trace.length - 1, Number(data.preset?.first_diff_step || 0)));
      setSelectedStep(focusStep);
      playerRef.current?.setTrace(data.trace);
      playerRef.current?.seek(focusStep);
      if (source === "demo") setApiStatus("demo");
      appendMessage({ role: "assistant", source, run: data });
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
      setLoadingPresetId(null);
    }
  }, [
    adaptiveTau,
    appendMessage,
    busy,
    generationType,
    nextGenerationMode,
    numSteps,
    penaltyWeight,
    presets,
    workspaceLoading,
  ]);

  const submitComposer = useCallback(async (rawPrompt, options = {}) => {
    if (isAblationRequest(rawPrompt)) {
      openAblation();
      return;
    }
    if (sourceMode !== "uploaded") {
      await runPrompt(rawPrompt, options);
      return;
    }
    const prompt = rawPrompt.trim();
    if (!prompt || busy) return;
    setInput("");
    appendMessage({ role: "user", text: prompt });
    const answerResult = await askAboutUploadedScore(prompt);
    if (answerResult?.answer) {
      appendMessage({ role: "assistant", text: answerResult.answer });
    }
  }, [appendMessage, askAboutUploadedScore, busy, openAblation, runPrompt, sourceMode]);

  const hearIssueLoop = useCallback((step) => {
    selectBeat(step);
    setCanvasTab("music");
    setCanvasOpen(true);
    setIssueLoopRequest((request) => request + 1);
  }, [selectBeat]);
  const magnifyDefect = useCallback((step) => {
    selectBeat(step);
    setMagnifyStep(Number(step));
    setCanvasTab("music");
    setCanvasOpen(true);
    setMagnifyIssueRequest((request) => request + 1);
  }, [selectBeat]);
  const setMagnifyFocusStep = useCallback((step) => {
    setMagnifyStep(Number(step));
  }, []);

  const openRecentSession = useCallback(async (session) => {
    setActiveView("workspace");
    setCanvasOpen(false);
    if (!session?.id) {
      setError("This recent session could not be opened.");
      return;
    }
    const restoredMessages = Array.isArray(session.messages) && session.messages.length
      ? session.messages
      : session.run?.trace?.length
        ? [
          { id: makeId(), role: "user", text: session.prompt || session.title },
          {
            id: makeId(),
            role: "assistant",
            source: session.source || "api",
            run: session.run,
            comparison: session.comparison || null,
          },
        ]
        : [];
    const latestRun = [...restoredMessages].reverse().find((message) => message.run)?.run
      || session.run
      || null;
    const latestComparison = [...restoredMessages]
      .reverse()
      .find((message) => message.comparison)?.comparison
      || session.comparison
      || null;
    const latestUploadMessage = [...restoredMessages].reverse().find((message) => (
      message.scoreId || message.score?.score_id
    ));
    const latestScore = latestUploadMessage?.score || session.uploadedScore || null;
    const latestScoreId = latestScore?.score_id
      || latestUploadMessage?.scoreId
      || null;
    const restoredSourceMode = session.sourceMode
      || (latestScoreId ? "uploaded" : "preset");
    let activeUploadedScore = restoredSourceMode === "uploaded"
      ? latestScore || uploadedScoresByIdRef.current[latestScoreId]
      : null;
    if (restoredSourceMode === "uploaded" && !activeUploadedScore && latestScoreId) {
      try {
        activeUploadedScore = await loadUploadedScoreById(latestScoreId);
      } catch (requestError) {
        setError(`Could not restore the uploaded score: ${requestError.message}`);
        return;
      }
    }
    if (!restoredMessages.length && !latestRun?.trace?.length && !activeUploadedScore) {
      setError("This recent session has no saved conversation to open.");
      return;
    }
    if (activeUploadedScore) cacheUploadedScore(activeUploadedScore);

    restoredSessionRef.current = true;
    playerRef.current?.pause();
    const sessionId = session.id;
    activeSessionIdRef.current = sessionId;
    setActiveSessionId(sessionId);
    const focusStep = Math.max(
      0,
      Math.min(
        (activeUploadedScore?.num_beats || latestRun?.trace?.length || 1) - 1,
        Number(session.selectedStep) || 0,
      ),
    );
    setMessages(restoredMessages);
    setResult(latestRun);
    setUploadedScore(activeUploadedScore);
    setSourceMode(restoredSourceMode);
    setComparison(latestComparison);
    setMode(session.mode || latestRun?.mode || "adaptive");
    setNextGenerationMode("adaptive");
    setPresetId(session.presetId || latestRun?.preset?.id || "");
    setActiveTrack("adaptive");
    setSelectedStep(focusStep);
    const activeTrace = latestComparison?.adaptive?.trace || latestRun?.trace || [];
    playerRef.current?.setTrace(activeUploadedScore ? [] : activeTrace);
    if (!activeUploadedScore && activeTrace.length) playerRef.current?.seek(focusStep);
    setPendingAction(null);
    setInput("");
    setError("");
    setCanvasOpen(Boolean(activeUploadedScore));
    setCanvasTab("music");
  }, [cacheUploadedScore, loadUploadedScoreById]);

  useEffect(() => {
    if (restoredInitialSessionRef.current) return;
    restoredInitialSessionRef.current = true;
    const session = recentSessions.find((item) => item.id === activeSessionId)
      || recentSessions[0];
    if (session) {
      openRecentSession(session);
      return;
    }
    const sessionId = activeSessionId || makeId();
    activeSessionIdRef.current = sessionId;
    setActiveSessionId(sessionId);
  }, [activeSessionId, openRecentSession, recentSessions]);

  const fillPrompt = useCallback((prompt) => {
    setInput(prompt);
    window.setTimeout(() => document.getElementById("cascade-prompt")?.focus(), 0);
  }, []);

  const changeMode = useCallback((nextMode) => {
    if (sourceMode === "uploaded") {
      if (!nextMode || nextMode === uploadedScore?.mode) return;
      setMode(nextMode);
      void applyUploadedAudit({ mode: nextMode });
      return;
    }
    if (!nextMode || nextMode === nextGenerationMode) return;
    setNextGenerationMode(nextMode);
    if (pendingAction) {
      setPendingAction(null);
      appendMessage({
        role: "assistant",
        text: "The pending request was canceled because the guardrail mode changed.",
      });
    }
  }, [appendMessage, applyUploadedAudit, nextGenerationMode, pendingAction, sourceMode, uploadedScore]);

  const compareFromCanvas = useCallback(() => {
    if (!presetId || busy) return;
    void runPrompt("Compare Strict vs CASCADe audio differences", { compare: true });
  }, [busy, presetId, runPrompt]);

  useEffect(() => {
    const onKeyDown = (event) => {
      const target = event.target;
      const isElement = target instanceof Element;
      const isTyping = isElement && (
        target.matches("input, textarea, select")
        || target.closest("[contenteditable=true]")
      );
      if (isTyping || event.altKey || event.ctrlKey || event.metaKey) return;
      const isButton = isElement && Boolean(target.closest("button, a, [role=button]"));
      if (event.code === "Space" && !isButton) {
        event.preventDefault();
        if (canvasOpen && sourceMode === "uploaded") {
          window.dispatchEvent(new CustomEvent("cascade:toggle-transport"));
        } else {
          togglePlayback();
        }
      } else if (canvasOpen && (event.key === "[" || event.key === "]")) {
        event.preventDefault();
        window.dispatchEvent(new CustomEvent("cascade:jump-flagged", {
          detail: { direction: event.key === "]" ? "next" : "previous" },
        }));
      } else if (canvasOpen && (event.key === "ArrowLeft" || event.key === "ArrowRight")) {
        event.preventDefault();
        selectBeat(selectedStep + (event.key === "ArrowRight" ? 1 : -1));
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [canvasOpen, selectBeat, selectedStep, sourceMode, togglePlayback]);

  const promptComposer = (
    <PromptComposer
      adaptiveTau={adaptiveTau}
      disabled={workspaceLoading || busy}
      mode={sourceMode === "uploaded" ? mode : nextGenerationMode}
      modes={modes}
      onChange={setInput}
      onModeChange={changeMode}
      onSubmit={submitComposer}
      onUploadScore={handleScoreUploaded}
      penaltyWeight={penaltyWeight}
      setAdaptiveTau={setAdaptiveTau}
      setPenaltyWeight={setPenaltyWeight}
      uploadDisabled={workspaceLoading || busy}
      uploading={scoreUploading}
      value={input}
    />
  );
  return (
    <div className={`app-shell ${sidebarCollapsed ? "sidebar-collapsed" : ""}`}>
      <Sidebar
        activeView={activeView}
        apiStatus={apiStatus}
        busy={busy}
        collapsed={sidebarCollapsed}
        loadingPresetId={loadingPresetId}
        onNewSession={startNewSession}
        onOpenAblation={openAblation}
        onOpenSession={openRecentSession}
        onRenameSession={renameRecentSession}
        onDeleteSession={deleteRecentSession}
        onSelectPreset={selectPresetAndGenerate}
        onToggle={() => setSidebarCollapsed((value) => !value)}
        presets={presets}
        presetId={presetId}
        recentSessions={recentSessions}
      />
      <div className={`workspace-area${activeView === "ablation" ? " ablation-workspace" : ""}`}>
        {activeView === "ablation" ? (
          <AblationLab
            benchmarks={ablationData}
            error={ablationError}
            loading={ablationLoading}
            presets={presets}
            onBackToWorkspace={() => {
              setActiveView("workspace");
            }}
            onRetry={() => {
              void loadAblationBenchmarks(true);
            }}
          />
        ) : (
          <>
        {!canvasOpen && (
          <header className="topbar">
            {sourceMode === "uploaded" && uploadedScore && (
              <div aria-label="Active uploaded score" className="topbar-left topbar-score-heading">
                <span className="topbar-score-title">{uploadedScore.title || "Uploaded score"}</span>
                <span className="topbar-score-meta">
                  {(uploadedScore.source_format || "score").toUpperCase()} · {uploadedScore.voice_names?.length || 0} voices · {uploadedScore.num_beats || 0} beats
                </span>
              </div>
            )}
            <div className="topbar-right">
              {result && (
                <span aria-label="Active guardrail mode" className="workspace-mode-badge">
                  Active · {MODE_SHORT_LABELS[mode] || mode}
                </span>
              )}
              <button
                aria-expanded={false}
                className="canvas-open-button"
                onClick={() => {
                  setCanvasTab("music");
                  setSidebarCollapsed(true);
                  setCanvasOpen(true);
                }}
                type="button"
              >
                <PanelLeftClose aria-hidden="true" size={15} />
                Open Canvas
              </button>
              <span className="corpus-badge">Bach 100 Ref: 6.62%</span>
            </div>
          </header>
        )}
        {error && (
          <div className="error-banner" role="alert">
            <span>{error}</span>
            {apiStatus === "error" && (
              <button className="artifact-button" onClick={() => window.location.reload()} type="button">
                Retry connection
              </button>
            )}
          </div>
        )}
        <div className={`workspace-content ${canvasOpen ? "canvas-open" : ""}`}>
          <section aria-label="Conversation" className="conversation-pane">
            <div className="chat-column">
              {messages.length === 0 && sourceMode !== "uploaded" ? (
                <main className="home-state">
                  <div aria-hidden="true" className="home-brand-mark">
                    <Sparkles size={35} strokeWidth={1.4} />
                  </div>
                  <h1>Explore Adaptive Music Guardrails</h1>
                  <p className="home-subtitle">
                    Create a Bach chorale, compare guardrail settings, or explore how the solver protects each musical choice.
                  </p>
                  <div className="home-composer-wrap">{promptComposer}</div>
                  <div className="starter-grid">
                    {STARTER_PROMPTS.map((prompt, index) => (
                      <button
                        className="starter-chip"
                        disabled={workspaceLoading || busy || !presetId}
                        key={prompt}
                        onClick={() => fillPrompt(prompt)}
                        type="button"
                      >
                        {index === 0 ? <AudioLines size={16} /> : index === 1 ? <ExternalLink size={16} /> : index === 2 ? <ChevronDown size={16} /> : <Sparkles size={16} />}
                        {prompt}
                      </button>
                    ))}
                  </div>
                  {workspaceLoading && <div className="loading-indicator" style={{ marginTop: 16 }}>Connecting to CASCADe…</div>}
                  <p className="composer-caption">{CAPTION}</p>
                </main>
              ) : (
                <>
                  {sourceMode === "uploaded" && uploadedScore ? (
                    <>
                      <TraceChat
                        answer={null}
                        fidelityGamma={fidelityGamma}
                        loading={busy}
                        mode={mode}
                        modes={modes}
                        onAsk={askAboutUploadedScore}
                        onFidelityGammaChange={updateUploadedGamma}
                        onModeChange={changeMode}
                        onOpenUploadedScore={openUploadedScoreById}
                        onHearLoop={hearIssueLoop}
                        onMagnifyDefect={magnifyDefect}
                        magnifyPhase={magnifyPhase}
                        magnifyStep={magnifyStep}
                        onRefresh={() => {}}
                        onSelectStep={selectBeat}
                        onJumpToBeat={jumpToUploadedBeat}
                        conversationMessages={messages}
                        onToggleFix={(step, applyFix) => {
                          void applyUploadedAudit({ toggleStep: step, applyFix });
                        }}
                        penaltyWeight={penaltyWeight}
                        result={null}
                        score={uploadedScore}
                        selectedStep={selectedStep}
                        tau={adaptiveTau}
                      />
                      <div className="composer-dock">
                        {promptComposer}
                        <p className="composer-caption">{CAPTION}</p>
                      </div>
                    </>
                  ) : (
                    <>
                      <ChatThread
                        activeBeat={selectedStep}
                        activeTrack={activeTrack}
                        benchmarks={benchmarks}
                        busy={busy}
                        comparison={comparison}
                        messages={messages}
                        onJumpToDifference={jumpToDifference}
                        onOpenCanvas={() => {
                          setCanvasTab("music");
                          setSidebarCollapsed(true);
                          setCanvasOpen(true);
                        }}
                        onOpenUploadedScore={openUploadedScoreById}
                        onSelectBeat={selectBeat}
                        onTogglePlayback={togglePlayback}
                        onTrackChange={setTrack}
                        playing={playing}
                      />
                      <div className="composer-dock">
                        {promptComposer}
                        <p className="composer-caption">{CAPTION}</p>
                      </div>
                    </>
                  )}
                </>
              )}
            </div>
          </section>
          {canvasOpen && (
            <CanvasDrawer
              activeTrack={activeTrack}
              benchmarks={benchmarks}
              bpm={bpm}
              comparing={comparing}
              comparison={comparison}
              initialTab={canvasTab}
              onBpmChange={setBpm}
              onClose={() => setCanvasOpen(false)}
              onJumpToDifference={jumpToDifference}
              onRequestComparison={compareFromCanvas}
              onSelectStep={selectBeat}
              onTogglePlayback={togglePlayback}
              onTrackChange={setTrack}
              playing={playing}
              result={result}
              selectedStep={selectedStep}
              uploadedScore={sourceMode === "uploaded" ? uploadedScore : null}
              mode={mode}
              audioVersion={audioVersion}
              onAudioVersionChange={setAudioVersion}
              issueLoopRequest={issueLoopRequest}
              magnifyIssueRequest={
                magnifyIssueRequest > handledMagnifyIssueRequest
                  ? magnifyIssueRequest
                  : 0
              }
              magnifyPhase={magnifyPhase}
              onMagnifyRequestHandled={setHandledMagnifyIssueRequest}
              onMagnifyPhaseChange={setMagnifyPhase}
              onMagnifyStart={setMagnifyFocusStep}
              onUpload={(file) => {
                void handleScoreUploaded(file);
              }}
              messages={messages}
              onAsk={askFromStudio}
              onHearLoop={hearIssueLoop}
              onMagnifyDefect={magnifyDefect}
              onToggleFix={(step, applyFix) => {
                void applyUploadedAudit({ toggleStep: step, applyFix });
              }}
              onScoreUpdate={handleScoreUpdate}
              onOpenUploadedScore={openUploadedScoreById}
              promptValue={input}
              onPromptChange={setInput}
              loading={busy || scoreUploading}
            />
          )}
        </div>
          </>
        )}
      </div>
    </div>
  );
}
