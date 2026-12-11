export const API_BASE = "http://127.0.0.1:8000";

const DEMO_PRESETS = [
  {
    id: "demo-bwv-26",
    chorale_index: 26,
    title: "BWV 2.6 — Chorale",
    num_beats: 16,
    diff_count: 4,
    first_diff_step: 3,
  },
  {
    id: "demo-bwv-48",
    chorale_index: 48,
    title: "BWV 4.8 — Chorale",
    num_beats: 16,
    diff_count: 3,
    first_diff_step: 5,
  },
  {
    id: "demo-bwv-105",
    chorale_index: 105,
    title: "BWV 105 — Chorale",
    num_beats: 16,
    diff_count: 4,
    first_diff_step: 7,
  },
];

const CHORDS = [
  [72, 67, 60, 48], [74, 69, 62, 50], [76, 67, 60, 52], [77, 69, 62, 53],
  [76, 71, 64, 52], [74, 69, 62, 50], [72, 67, 60, 48], [71, 67, 62, 43],
  [72, 67, 64, 48], [74, 69, 62, 50], [76, 72, 67, 52], [77, 72, 65, 53],
  [79, 74, 67, 55], [77, 72, 65, 53], [76, 71, 64, 52], [72, 72, 67, 48],
];
const UNCERTAINTY = [0.42, 0.38, 0.51, 0.73, 0.61, 0.35, 0.39, 0.69, 0.57, 0.46, 0.67, 0.72, 0.49, 0.43, 0.55, 0.32];
const SOFT_RULES = [
  { rule: "melodic_leap", label: "Melodic Leap Limit", plain_meaning: "Avoids large jumps between nearby notes", weight: 5 },
  { rule: "parallel_fifths", label: "Parallel 5ths", plain_meaning: "Keeps two voices from moving in locked fifths", weight: 3 },
  { rule: "dissonance_resolution", label: "Dissonance Resolution", plain_meaning: "Resolves tense notes smoothly", weight: 2 },
];

function isNetworkFailure(error) {
  return error instanceof TypeError && /fetch|network|load/i.test(error.message);
}

async function requestJson(path, options) {
  const response = await fetch(`${API_BASE}${path}`, options);
  const body = await response.json();
  if (!response.ok) {
    throw new Error(body?.detail || `CASCADe API returned ${response.status}`);
  }
  return body;
}

export async function uploadScore(file, { mode = "adaptive", fidelityGamma = 1.5 } = {}) {
  const form = new FormData();
  form.append("file", file);
  form.append("mode", mode);
  form.append("fidelity_gamma", String(fidelityGamma));
  return requestJson("/upload-score", { method: "POST", body: form });
}

export async function getUploadedScore(scoreId) {
  if (!scoreId) throw new Error("An uploaded score ID is required.");
  return requestJson(`/uploaded-scores/${encodeURIComponent(scoreId)}`);
}

export async function auditUploadedScore({
  scoreId,
  mode,
  fidelityGamma,
  acceptedSteps,
  toggleStep,
  applyFix,
}) {
  const body = { score_id: scoreId };
  if (mode !== undefined) body.mode = mode;
  if (fidelityGamma !== undefined) body.fidelity_gamma = fidelityGamma;
  if (acceptedSteps !== undefined) body.accepted_steps = acceptedSteps;
  if (toggleStep !== undefined) body.toggle_step = toggleStep;
  if (applyFix !== undefined) body.apply_fix = applyFix;
  return requestJson("/audit-repair", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

function noteName(midi) {
  const names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  return `${names[midi % 12]}${Math.floor(midi / 12) - 1}`;
}

function runNarrative(mode, trace, summary) {
  const beats = trace.length;
  const blocked = summary.total_hard_blocked;
  if (mode === "adaptive") {
    const peak = trace.reduce((best, beat, index) => (
      beat.uncertainty > trace[best].uncertainty ? index : best
    ), 0);
    const relaxed = trace
      .map((beat, index) => beat.soft_violations?.length ? index + 1 : null)
      .filter(Boolean);
    const beatList = relaxed.slice(0, 4).map((beat) => `Beat ${beat}`).join(", ");
    const relaxedSentence = relaxed.length
      ? `On ${relaxed.length} confident ${relaxed.length === 1 ? "beat" : "beats"} (${beatList}), CASCADe loosened minor style rules so the music flowed naturally.`
      : "Every beat passed all minor style rules cleanly.";
    return `CASCADe generated ${beats} beats. Core safety rules stayed 100% locked and blocked ${blocked} invalid chords (0 safety errors). The AI was least sure at Beat ${peak + 1} (${Math.round(trace[peak].uncertainty * 100)}% uncertain), so CASCADe enforced strict rules there to prevent mistakes. ${relaxedSentence} Click Beat ${peak + 1} or an amber beat on the chart to see why.`;
  }
  if (mode === "strict") {
    return `CASCADe generated ${beats} beats with all safety and minor style rules forced to 100% strictness. It blocked ${blocked} invalid chords and had 0 rule breaks, even when the AI preferred a smoother musical choice.`;
  }
  if (mode === "always_relaxed") {
    return `CASCADe generated ${beats} beats with minor style rules turned off; only core safety rules stayed active. This led to ${summary.soft_violations} style mistakes across the passage, while ${blocked} invalid chords were blocked.`;
  }
  if (mode === "scheduled") {
    return `CASCADe generated ${beats} beats using a fixed beat-by-beat timer for minor style rules. The timer ignores whether the AI is confident or guessing; core safety rules blocked ${blocked} invalid chords.`;
  }
  return `CASCADe generated ${beats} beats using one constant fixed penalty for minor style rules, regardless of the AI's confidence. Core safety rules blocked ${blocked} invalid chords.`;
}

export function makeDemoGeneration({
  presetId = DEMO_PRESETS[0].id,
  mode = "adaptive",
  numSteps = 16,
  adaptiveTau = 0.6455,
  penaltyWeight = 0.12,
}) {
  const preset = DEMO_PRESETS.find((item) => item.id === presetId) || DEMO_PRESETS[0];
  const length = Math.max(4, Math.min(Number(numSteps) || 16, 24));
  const trace = Array.from({ length }, (_, index) => {
    const base = CHORDS[index % CHORDS.length];
    const highUncertainty = UNCERTAINTY[index % UNCERTAINTY.length] > adaptiveTau;
    const chord = {
      S: base[0] + (mode === "strict" && [3, 5, 9, 12].includes(index) ? -1 : 0),
      A: base[1],
      T: base[2],
      B: base[3],
    };
    const blocked = [2, 0, 1, 2, 1, 0, 3, 1, 0, 2, 1, 0, 2, 1, 0, 1][index % 16];
    const activeScale = mode === "adaptive"
      ? (highUncertainty ? 1 : penaltyWeight)
      : mode === "strict"
        ? 1
        : mode === "always_relaxed"
          ? 0
          : mode === "scheduled"
            ? (index % 4 < 2 ? 0.3 : 1)
            : penaltyWeight;
    const softRuleBreak = mode === "always_relaxed"
      ? index > 0 && index % 4 === 2
      : mode === "adaptive"
        ? index === 6
        : mode === "fixed_soft"
          ? index > 0 && index % 5 === 3
          : mode === "scheduled"
            ? index > 0 && index % 4 === 2
            : false;
    const softViolations = softRuleBreak
      ? [SOFT_RULES[index % SOFT_RULES.length].rule]
      : [];
    const ruleDetails = SOFT_RULES.map((rule, ruleIndex) => ({
      ...rule,
      effective_weight: softViolations.includes(rule.rule) ? 0.35 : rule.weight,
      violated: softViolations.includes(rule.rule) && ruleIndex === index % SOFT_RULES.length,
    }));
    const noteNames = Object.fromEntries(Object.entries(chord).map(([voice, midi]) => [voice, noteName(midi)]));
    const uncertainty = UNCERTAINTY[index % UNCERTAINTY.length];
    const explanationCard = {
      headline: softViolations.length
        ? mode === "always_relaxed"
          ? `Beat ${index + 1}: Style mistake (minor rules turned off)`
          : highUncertainty
            ? `Beat ${index + 1}: Minor rule bent despite low confidence`
            : `Beat ${index + 1}: Minor style rule loosened (AI was confident)`
        : `Beat ${index + 1}: Clean harmony (all rules passed)`,
      summary: `At Beat ${index + 1}, the AI was ${uncertainty < 0.45 ? "fairly confident" : "less sure"} (${Math.round(uncertainty * 100)}% uncertain, compared with the ${Math.round(adaptiveTau * 100)}% caution limit). ${softViolations.length ? `CASCADe lowered the penalty for "${ruleDetails.find((rule) => rule.violated)?.label}" so the voices could move naturally, while core safety rules stayed locked.` : "CASCADe kept safety and style rules in place for this choice."}`,
      why_it_matters: highUncertainty
        ? "Because the AI was unsure here, CASCADe kept strict rules to prevent unsafe notes."
        : "CASCADe can allow a safe, natural note when the AI is confident.",
    };
    return {
      step: index,
      uncertainty,
      active_scale: activeScale,
      chord,
      note_names: noteNames,
      soft_violations: softViolations,
      rule_details: ruleDetails,
      hard_guardrails: { blocked_candidates: blocked },
      explanation: explanationCard.summary,
      explanation_card: explanationCard,
      lattice_preview: Array.from({ length: 5 }, (_, candidateIndex) => ({
        nll: 2.1 + candidateIndex * 0.31 + Math.abs(candidateIndex - 2) * 0.08,
        is_selected: candidateIndex === 2,
        is_hard_blocked: candidateIndex === 0 && blocked > 0,
      })),
    };
  });
  const blockedCount = trace.reduce((total, beat) => total + beat.hard_guardrails.blocked_candidates, 0);
  const softCount = trace.slice(1).reduce((total, beat) => total + beat.soft_violations.length, 0);
  const summary = {
    total_hard_blocked: blockedCount,
    hard_violation_rate: 0,
    soft_violations: softCount,
    soft_violation_rate: softCount / Math.max(length - 1, 1),
    mean_nll_per_step: 2.5419,
    runtime_ms: 42,
  };
  return {
    mode,
    trace,
    summary,
    run_narrative: runNarrative(mode, trace, summary),
    preset: {
      ...preset,
      num_beats: length,
      first_diff_step: preset.first_diff_step,
    },
    adaptive_tau: adaptiveTau,
    penalty_weight: penaltyWeight,
    generation_type: "teacher_forced",
    demo_mode: true,
  };
}

function demoBenchmarks() {
  const rows = [
    { mode: "always_relaxed", label: "Always-Relaxed", soft_violation_rate: 0.142, mean_nll_per_step: 2.73, strict_rejection_rate: 0.08 },
    { mode: "strict", label: "Strict", soft_violation_rate: 0, mean_nll_per_step: 2.81, strict_rejection_rate: 0.87 },
    { mode: "fixed_soft", label: "Fixed Soft", soft_violation_rate: 0.073, mean_nll_per_step: 2.59, strict_rejection_rate: 0.24 },
    { mode: "scheduled", label: "Scheduled", soft_violation_rate: 0.061, mean_nll_per_step: 2.56, strict_rejection_rate: 0.19 },
    { mode: "adaptive", label: "CASCADe (Ours)", soft_violation_rate: 0.0503, mean_nll_per_step: 2.5419, strict_rejection_rate: 0.14 },
  ];
  return {
    ablation_summary: {
      modes: rows,
      human_reference: {
        label: "Human Bach Ref",
        soft_violation_rate: 0.0662,
        mean_nll_per_step: null,
        strict_rejection_rate: 0.87,
      },
      calibration: { adaptive_tau: 0.6455, penalty_weight: 0.12 },
      pareto_sweep: rows.map((row, index) => ({
        mode: row.mode,
        soft_violation_rate: row.soft_violation_rate,
        mean_nll_per_step: row.mean_nll_per_step,
        musicality_score: 1 - index * 0.08,
      })),
    },
    bach_baseline: { soft_violation_rate: 0.0662 },
    uncertainty_validation: { tested_chorales: 50 },
  };
}

export async function loadWorkspaceData() {
  try {
    const [health, presetsResult, benchmarks] = await Promise.all([
      requestJson("/health"),
      requestJson("/presets"),
      requestJson("/benchmarks"),
    ]);
    return {
      health,
      presets: presetsResult.presets,
      modes: presetsResult.modes,
      benchmarks,
      defaults: {
        adaptiveTau: presetsResult.default_tau,
        penaltyWeight: presetsResult.default_penalty_weight,
      },
      source: "api",
    };
  } catch (error) {
    if (!isNetworkFailure(error)) throw error;
    return {
      health: null,
      presets: DEMO_PRESETS,
      modes: [
        { id: "adaptive", label: "CASCADe (Confidence-Adaptive)" },
        { id: "strict", label: "Strict Guardrails" },
        { id: "fixed_soft", label: "Fixed Soft Guardrails" },
        { id: "scheduled", label: "Scheduled Guardrails" },
        { id: "always_relaxed", label: "Always-Relaxed" },
      ],
      benchmarks: demoBenchmarks(),
      defaults: { adaptiveTau: 0.6455, penaltyWeight: 0.12 },
      source: "demo",
    };
  }
}

export async function loadAblationData() {
  return requestJson("/benchmarks");
}

export async function generateSequence(params, { allowDemoFallback = true } = {}) {
  try {
    const data = await requestJson("/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        preset_id: params.presetId,
        mode: params.mode,
        generation_type: params.generationType || "teacher_forced",
        num_steps: params.numSteps || 16,
        penalty_weight: params.penaltyWeight,
        adaptive_tau: params.adaptiveTau,
        beam_width: 16,
      }),
    });
    return { data, source: "api" };
  } catch (error) {
    if (!allowDemoFallback || !isNetworkFailure(error)) throw error;
    return { data: makeDemoGeneration(params), source: "demo" };
  }
}

export async function compareSequences(params, { allowDemoFallback = true } = {}) {
  try {
    const data = await requestJson("/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        preset_id: params.presetId,
        generation_type: params.generationType || "teacher_forced",
        num_steps: params.numSteps || 16,
        penalty_weight: params.penaltyWeight,
        adaptive_tau: params.adaptiveTau,
        beam_width: 16,
      }),
    });
    return { data, source: "api" };
  } catch (error) {
    if (!isNetworkFailure(error) || !allowDemoFallback) throw error;
    const adaptive = makeDemoGeneration({ ...params, mode: "adaptive" });
    const strict = makeDemoGeneration({ ...params, mode: "strict" });
    const diffSteps = [];
    const diffVoicesByStep = {};
    for (let index = 0; index < Math.min(adaptive.trace.length, strict.trace.length); index += 1) {
      const voices = Object.keys(adaptive.trace[index].chord).filter(
        (voice) => adaptive.trace[index].chord[voice] !== strict.trace[index].chord[voice],
      );
      if (voices.length) {
        diffSteps.push(index);
        diffVoicesByStep[index] = voices;
      }
    }

    return {
      data: {
        strict,
        adaptive,
        diff_steps: diffSteps,
        diff_voices_by_step: diffVoicesByStep,
        demo_mode: true,
      },
      source: "demo",
    };
  }
}

export async function askAboutSequence(params) {
  try {
    const data = await requestJson("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: params.question,
        trace: params.run?.trace || [],
        summary: params.run?.summary || {},
        mode: params.mode,
        adaptive_tau: params.adaptiveTau,
        penalty_weight: params.penaltyWeight,
      }),
    });
    return { data, source: "api" };
  } catch (error) {
    if (!isNetworkFailure(error)) throw error;
    const trace = params.run?.trace || [];
    const beatMatch = params.question.match(/beat\s+(\d+)/i);
    if (beatMatch && trace.length) {
      const index = Math.max(0, Math.min(trace.length - 1, Number(beatMatch[1]) - 1));
      const explanation = trace[index].explanation_card?.summary || trace[index].explanation;
      return {
        data: { answer: explanation || `Beat ${index + 1} was checked with core safety rules still locked.` },
        source: "demo",
      };
    }
    if (/least sure|uncertain|confidence/i.test(params.question) && trace.length) {
      const index = trace.reduce((best, beat, current) => (
        beat.uncertainty > trace[best].uncertainty ? current : best
      ), 0);
      return {
        data: {
          answer: `The AI was least sure at Beat ${index + 1} (${Math.round(trace[index].uncertainty * 100)}% uncertain). CASCADe kept the minor style rules strict on that beat.`,
          focus_step: index,
        },
        source: "demo",
      };
    }
    if (/blocked|bad chord|invalid chord/i.test(params.question)) {
      return {
        data: {
          answer: `Core safety rules blocked ${params.run?.summary?.total_hard_blocked || 0} invalid chord options across this passage. No unsafe chords were included in the final music.`,
        },
        source: "demo",
      };
    }
    return {
      data: { answer: params.run?.run_narrative || "Generate a passage to see how its guardrails worked." },
      source: "demo",
    };
  }
}

async function postJson(path, body) {
  return requestJson(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body ?? {}),
  });
}

export async function setScoreNotation(scoreId, { layout, ensembleProfile } = {}) {
  const body = {};
  if (layout) body.layout = layout;
  if (ensembleProfile) body.ensemble_profile = ensembleProfile;
  return postJson(`/score/${encodeURIComponent(scoreId)}/notation`, body);
}

export async function askHarmonyCoach({
  scoreId,
  message,
  selectedStep,
  selectedMeasure,
  activeVoice,
  history = [],
  includeDiagnostics = false,
}) {
  return postJson("/chat/musical", {
    score_id: scoreId,
    message,
    selected_step: Number.isInteger(selectedStep) ? selectedStep : null,
    selected_measure: Number.isInteger(selectedMeasure) ? selectedMeasure : null,
    active_voice: activeVoice || null,
    history: history.slice(-6),
    include_diagnostics: includeDiagnostics,
  });
}

export async function getAlternatives(scoreId, { step, windowBefore = 0, windowAfter = 0 }) {
  return postJson(`/score/${encodeURIComponent(scoreId)}/alternatives`, {
    step,
    window_before: windowBefore,
    window_after: windowAfter,
  });
}

export async function applyAlternative(scoreId, alternativeId) {
  return postJson(`/score/${encodeURIComponent(scoreId)}/apply-alternative`, {
    alternative_id: alternativeId,
  });
}

export async function undoConstraints(scoreId) {
  return postJson(`/score/${encodeURIComponent(scoreId)}/constraints/undo`, {});
}

export async function getPreferenceProfile() {
  return requestJson("/preferences/profile");
}

export async function resetPreferences() {
  return postJson("/preferences/reset", {});
}
