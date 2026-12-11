import { useCallback, useEffect, useRef, useState } from "react";
import {
  ArrowLeft,
  LoaderCircle,
  Play,
  RotateCw,
  Square,
} from "lucide-react";
import { generateSequence } from "../api/cascadeApi.js";
import { playNoteEvents } from "../audio/satbPlayer.js";
import {
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const MODES = [
  ["always_relaxed", "Always-Relaxed"],
  ["strict", "Strict"],
  ["fixed_soft", "Fixed Soft"],
  ["scheduled", "Scheduled"],
  ["adaptive", "CASCADe (Adaptive)"],
];
const MODE_COLORS = {
  always_relaxed: "#9AA0A6",
  strict: "#E3E3E3",
  fixed_soft: "#AECBFA",
  scheduled: "#FDD663",
  adaptive: "#8AB4F8",
};
const AUROC_SOURCES = [
  ["margin_uncertainty", "Top-2 Margin"],
  ["mc_dropout_variance", "MC Dropout"],
  ["attention_entropy", "Attention Entropy"],
];
const COMPARISON_VOICES = ["S", "A", "T", "B"];
const VOICE_LABELS = {
  S: "Soprano",
  A: "Alto",
  T: "Tenor",
  B: "Bass",
};
const MODE_SHORT_LABELS = {
  always_relaxed: "Always-Relaxed",
  strict: "Strict",
  fixed_soft: "Fixed Soft",
  scheduled: "Scheduled",
  adaptive: "CASCADe",
};

function noteName(midi) {
  const value = Number(midi);
  if (!Number.isFinite(value)) return "—";
  const names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  return `${names[((value % 12) + 12) % 12]}${Math.floor(value / 12) - 1}`;
}

function traceToPianoEvents(trace) {
  const beatDuration = 60 / 92;
  return trace.flatMap((beat, step) => Object.entries(beat.chord || {})
    .map(([voice, midi]) => ({
      id: `ablation-${step}-${voice}`,
      step,
      voice,
      midi: Number(midi),
      active_midi: Number(midi),
      start_sec: step * beatDuration,
      duration_sec: beatDuration * 0.88,
      velocity: 92,
    }))
    .filter((event) => Number.isFinite(event.midi)));
}

function compareTraces(runA, runB) {
  const diffSteps = [];
  const diffVoicesByStep = {};
  const length = Math.min(runA.trace.length, runB.trace.length);
  for (let index = 0; index < length; index += 1) {
    const changedVoices = COMPARISON_VOICES.filter(
      (voice) => runA.trace[index]?.chord?.[voice] !== runB.trace[index]?.chord?.[voice],
    );
    if (changedVoices.length) {
      diffSteps.push(index);
      diffVoicesByStep[index] = changedVoices;
    }
  }
  return { diffSteps, diffVoicesByStep };
}

function softViolationCount(run) {
  const reported = Number(
    run?.summary?.soft_violation_count ?? run?.summary?.soft_violations,
  );
  if (Number.isFinite(reported)) return reported;
  return (run?.trace || []).reduce(
    (total, beat) => total + (beat.soft_violations?.length || 0),
    0,
  );
}

function hardViolationCount(run) {
  const reported = Number(
    run?.summary?.hard_violation_count ?? run?.summary?.hard_violations,
  );
  if (Number.isFinite(reported)) return reported;
  return Number(run?.summary?.hard_violation_rate) === 0 ? 0 : null;
}

function ComparisonMetric({ label, value }) {
  return (
    <div className="ablation-comparator-metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function percentage(value) {
  return value == null || !Number.isFinite(Number(value))
    ? "—"
    : `${(Number(value) * 100).toFixed(2)}%`;
}

function fixed(value, places = 4) {
  return value == null || !Number.isFinite(Number(value))
    ? "—"
    : Number(value).toFixed(places);
}

function getModeRows(benchmarks) {
  const summary = benchmarks?.ablation_summary || {};
  const aggregates = summary.mode_aggregates || {};
  const directRows = summary.modes || [];
  return MODES.map(([mode, label]) => {
    const aggregate = aggregates[mode] || directRows.find((row) => row.mode === mode) || {};
    const feasibility = aggregate.feasibility_rate;
    const hardViolations = aggregate.hard_violation_rate
      ?? (feasibility == null ? null : Math.max(0, 1 - Number(feasibility)));
    return {
      mode,
      label,
      chorales: aggregate.num_chorales,
      soft: aggregate.soft_violation_rate_mean ?? aggregate.soft_violation_rate,
      nll: aggregate.mean_nll_per_step_mean ?? aggregate.mean_nll_per_step,
      hardViolations,
      rejection: aggregate.strict_filter_rejection_rate ?? aggregate.strict_rejection_rate,
    };
  });
}

function PlotTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const point = payload[0].payload;
  return (
    <div className="chart-tooltip">
      <strong>{point.label}</strong>
      <p>Soft-rule rate: {percentage(point.softRate)}</p>
      <p>Mean NLL / step: {fixed(point.nll)}</p>
      <p>Penalty weight: {fixed(point.penaltyWeight, 2)}</p>
    </div>
  );
}

function ParetoPlot({ benchmarks, humanRate }) {
  const calibrationWeight = Number(benchmarks?.ablation_summary?.calibration?.penalty_weight);
  const points = (benchmarks?.pareto_sweep || [])
    .map((row, index) => {
      const softRate = Number(row.soft_violation_rate);
      const nll = Number(row.mean_nll_per_step);
      const penaltyWeight = Number(row.penalty_weight);
      if (!Number.isFinite(softRate) || !Number.isFinite(nll)) return null;
      const modeLabel = MODES.find(([mode]) => mode === row.mode)?.[1] || row.mode;
      return {
        key: `${row.mode}-${row.penalty_weight}-${index}`,
        mode: row.mode,
        label: modeLabel,
        softRate,
        nll,
        penaltyWeight,
        calibrated: row.mode === "adaptive"
          && Number.isFinite(calibrationWeight)
          && Math.abs(penaltyWeight - calibrationWeight) < 0.0001,
      };
    })
    .filter(Boolean);
  if (!points.length) {
    return <div className="small-note">Pareto results are not available in the benchmark response.</div>;
  }
  const maxX = Math.ceil(
    Math.max(10, ...points.map((point) => point.softRate * 100)) * 1.12 / 5,
  ) * 5;
  const minY = Math.floor((Math.min(...points.map((point) => point.nll)) - 0.1) * 10) / 10;
  const maxY = Math.ceil((Math.max(...points.map((point) => point.nll)) + 0.1) * 10) / 10;

  return (
    <>
      <div aria-label="Pareto frontier: soft-rule rate versus mean NLL" className="chart-wrap ablation-chart-wrap" role="img">
        <ResponsiveContainer height="100%" width="100%">
          <ScatterChart margin={{ top: 14, right: 24, bottom: 30, left: 18 }}>
            <CartesianGrid stroke="#2F3136" strokeDasharray="2 4" />
            <XAxis
              dataKey="xValue"
              domain={[0, maxX]}
              label={{
                value: "Soft-Rule Violation Rate (%)",
                fill: "#9AA0A6",
                fontSize: 10,
                position: "insideBottom",
                offset: -18,
              }}
              name="Soft-Rule Violation Rate"
              tick={{ fill: "#9AA0A6", fontSize: 9 }}
              tickFormatter={(value) => `${value}%`}
              type="number"
            />
            <YAxis
              dataKey="nll"
              domain={[minY, maxY]}
              label={{
                value: "Musicality · NLL / step",
                angle: -90,
                fill: "#9AA0A6",
                fontSize: 10,
                position: "insideLeft",
              }}
              name="Musicality (NLL / step)"
              tick={{ fill: "#9AA0A6", fontSize: 9 }}
              type="number"
              width={52}
            />
            <Tooltip content={<PlotTooltip />} />
            {Number.isFinite(Number(humanRate)) && (
              <ReferenceLine
                label={{
                  value: `Bach 100 · ${percentage(humanRate)}`,
                  fill: "#FDD663",
                  fontSize: 9,
                  position: "insideTopRight",
                }}
                stroke="#FDD663"
                strokeDasharray="4 4"
                x={Number(humanRate) * 100}
              />
            )}
            {points.map((point) => (
              <Scatter
                data={[{ ...point, xValue: point.softRate * 100 }]}
                fill={MODE_COLORS[point.mode] || "#9AA0A6"}
                key={point.key}
                name={point.label}
                shape={point.calibrated ? "star" : "circle"}
              />
            ))}
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <div className="chart-legend">
        {MODES.filter(([mode]) => points.some((point) => point.mode === mode)).map(([mode, label]) => (
          <span className="legend-key" key={mode}>
            <span className="legend-swatch" style={{ background: MODE_COLORS[mode] }} />
            {label}
          </span>
        ))}
        <span className="small-note">The star marks CASCADe’s calibrated setting.</span>
      </div>
    </>
  );
}

export default function AblationLab({
  benchmarks,
  error = "",
  loading = false,
  onBackToWorkspace,
  onRetry,
  presets = [],
}) {
  const rows = getModeRows(benchmarks);
  const summary = benchmarks?.ablation_summary || {};
  const human = summary.human_reference || {};
  const humanRate = human.soft_violation_rate ?? benchmarks?.bach_baseline?.soft_violation_rate;
  const uncertaintyMetrics = benchmarks?.uncertainty_validation?.signal_metrics || {};
  const uncertaintyRows = AUROC_SOURCES
    .map(([id, label]) => ({ id, label, metrics: uncertaintyMetrics[id] }))
    .filter((row) => row.metrics);
  const firstDivergentPreset = presets.find((preset) => Number(preset.diff_count) > 0) || presets[0];
  const [comparisonPresetId, setComparisonPresetId] = useState(firstDivergentPreset?.id || "");
  const [modeA, setModeA] = useState("strict");
  const [modeB, setModeB] = useState("adaptive");
  const [comparison, setComparison] = useState(null);
  const [comparisonLoading, setComparisonLoading] = useState(false);
  const [comparisonError, setComparisonError] = useState("");
  const [selectedDiffStep, setSelectedDiffStep] = useState(0);
  const [playingMode, setPlayingMode] = useState(null);
  const [phrasePhase, setPhrasePhase] = useState("");
  const [playbackError, setPlaybackError] = useState("");
  const comparisonRequestRef = useRef(0);
  const playbackRequestRef = useRef(0);
  const audioControllerRef = useRef(null);
  const phaseTimerRef = useRef(null);
  const phaseDelayResolveRef = useRef(null);
  const diffSteps = comparison?.diffSteps || [];
  const selectedPreset = presets.find((preset) => preset.id === comparisonPresetId);
  const modeALabel = MODE_SHORT_LABELS[modeA] || modeA;
  const modeBLabel = MODE_SHORT_LABELS[modeB] || modeB;

  const stopPlayback = useCallback(() => {
    playbackRequestRef.current += 1;
    audioControllerRef.current?.stop();
    audioControllerRef.current = null;
    if (phaseTimerRef.current !== null) {
      window.clearTimeout(phaseTimerRef.current);
      phaseTimerRef.current = null;
    }
    phaseDelayResolveRef.current?.();
    phaseDelayResolveRef.current = null;
    setPlayingMode(null);
    setPhrasePhase("");
  }, []);

  const requestComparison = useCallback(async () => {
    if (!comparisonPresetId) return;
    const requestId = ++comparisonRequestRef.current;
    stopPlayback();
    setComparison(null);
    setComparisonLoading(true);
    setComparisonError("");
    setPlaybackError("");
    try {
      const requestParams = {
        presetId: comparisonPresetId,
        generationType: "teacher_forced",
        numSteps: selectedPreset?.num_beats || 16,
        adaptiveTau: benchmarks?.ablation_summary?.calibration?.adaptive_tau,
        penaltyWeight: benchmarks?.ablation_summary?.calibration?.penalty_weight,
      };
      const [resultA, resultB] = await Promise.all([
        generateSequence({ ...requestParams, mode: modeA }, { allowDemoFallback: false }),
        generateSequence({ ...requestParams, mode: modeB }, { allowDemoFallback: false }),
      ]);
      if (requestId !== comparisonRequestRef.current) return;
      if (!resultA.data.trace?.length || !resultB.data.trace?.length) {
        throw new Error("The API did not return playable traces for both selected modes.");
      }
      const { diffSteps: nextDiffSteps, diffVoicesByStep } = compareTraces(
        resultA.data,
        resultB.data,
      );
      setComparison({
        runA: resultA.data,
        runB: resultB.data,
        diffSteps: nextDiffSteps,
        diffVoicesByStep,
      });
      setSelectedDiffStep(nextDiffSteps[0] ?? 0);
    } catch (requestError) {
      if (requestId === comparisonRequestRef.current) {
        setComparisonError(requestError.message || "Could not compare the selected modes.");
      }
    } finally {
      if (requestId === comparisonRequestRef.current) setComparisonLoading(false);
    }
  }, [
    benchmarks,
    comparisonPresetId,
    modeA,
    modeB,
    selectedPreset?.num_beats,
    stopPlayback,
  ]);

  useEffect(() => {
    if (!presets.length) return;
    if (!presets.some((preset) => preset.id === comparisonPresetId)) {
      setComparisonPresetId(firstDivergentPreset?.id || "");
    }
  }, [comparisonPresetId, firstDivergentPreset?.id, presets]);

  useEffect(() => {
    if (comparisonPresetId) void requestComparison();
  }, [comparisonPresetId, modeA, modeB, requestComparison]);

  useEffect(() => () => {
    comparisonRequestRef.current += 1;
    stopPlayback();
  }, [stopPlayback]);

  const playTrack = useCallback(async (track) => {
    if (playingMode === track) {
      stopPlayback();
      return;
    }
    const run = track === "modeA" ? comparison?.runA : comparison?.runB;
    if (!run?.trace?.length) return;
    stopPlayback();
    const requestId = playbackRequestRef.current;
    setPlaybackError("");
    setPlayingMode(track);
    try {
      const controller = await playNoteEvents(traceToPianoEvents(run.trace), {
        instrument: "piano",
        version: "fixed",
        startSec: 0,
        endSec: run.trace.length * 60 / 92,
        onStop: () => {
          if (playbackRequestRef.current !== requestId) return;
          audioControllerRef.current = null;
          setPlayingMode(null);
        },
      });
      if (playbackRequestRef.current !== requestId) {
        controller.stop();
        return;
      }
      audioControllerRef.current = controller;
    } catch (requestError) {
      if (playbackRequestRef.current === requestId) {
        setPlayingMode(null);
        setPlaybackError(`Audio playback failed: ${requestError.message}`);
      }
    }
  }, [comparison, playingMode, stopPlayback]);

  const playDifferingPhrase = useCallback(async () => {
    if (playingMode === "phrase") {
      stopPlayback();
      return;
    }
    if (!comparison?.diffSteps?.length) return;
    stopPlayback();
    const requestId = playbackRequestRef.current;
    setPlaybackError("");
    setPlayingMode("phrase");
    const traceLength = Math.min(comparison.runA.trace.length, comparison.runB.trace.length);
    const phraseStartBeat = Math.max(0, Math.min(selectedDiffStep - 2, traceLength - 4));
    const phraseEndBeat = Math.min(traceLength, phraseStartBeat + 4);
    const startSec = phraseStartBeat * 60 / 92;
    const endSec = phraseEndBeat * 60 / 92;
    const playRun = (run) => new Promise((resolve, reject) => {
      let completed = false;
      const finish = () => {
        if (completed) return;
        completed = true;
        if (playbackRequestRef.current === requestId) audioControllerRef.current = null;
        resolve();
      };
      playNoteEvents(traceToPianoEvents(run.trace), {
        instrument: "piano",
        version: "fixed",
        startSec,
        endSec,
        onStop: finish,
      }).then((controller) => {
        if (playbackRequestRef.current !== requestId) {
          controller.stop();
          finish();
          return;
        }
        audioControllerRef.current = controller;
      }).catch(reject);
    });

    try {
      setPhrasePhase(`Mode A (${modeALabel})…`);
      await playRun(comparison.runA);
      if (playbackRequestRef.current !== requestId) return;
      setPhrasePhase(`Mode A complete · switching to Mode B…`);
      await new Promise((resolve) => {
        phaseDelayResolveRef.current = resolve;
        phaseTimerRef.current = window.setTimeout(() => {
          phaseTimerRef.current = null;
          phaseDelayResolveRef.current = null;
          resolve();
        }, 400);
      });
      if (playbackRequestRef.current !== requestId) return;
      setPhrasePhase(`Mode B (${modeBLabel})…`);
      await playRun(comparison.runB);
      if (playbackRequestRef.current === requestId) {
        setPlayingMode(null);
        setPhrasePhase("");
      }
    } catch (requestError) {
      if (playbackRequestRef.current === requestId) {
        stopPlayback();
        setPlaybackError(`Phrase playback failed: ${requestError.message}`);
      }
    }
  }, [
    comparison,
    modeALabel,
    modeBLabel,
    playingMode,
    selectedDiffStep,
    stopPlayback,
  ]);

  const runA = comparison?.runA;
  const runB = comparison?.runB;
  const beatA = runA?.trace?.[selectedDiffStep];
  const beatB = runB?.trace?.[selectedDiffStep];
  const changedVoices = comparison?.diffVoicesByStep?.[selectedDiffStep] || [];
  const summaryA = runA?.summary || {};
  const summaryB = runB?.summary || {};
  const softRateA = summaryA.soft_violation_rate
    ?? softViolationCount(runA) / Math.max(1, (runA?.trace?.length || 1) - 1);
  const softRateB = summaryB.soft_violation_rate
    ?? softViolationCount(runB) / Math.max(1, (runB?.trace?.length || 1) - 1);

  return (
    <main className="ablation-page">
      <header className="ablation-page-header">
        <div>
          <h1>Ablation Lab · 50-Chorale Guardrail Evaluation</h1>
          <p>Bach 100-Chorale Reference (6.62% soft-violation rate) vs. 5 Solver Modes</p>
        </div>
        <button className="ablation-back-button" onClick={onBackToWorkspace} type="button">
          <ArrowLeft aria-hidden="true" size={15} />
          Back to Workspace
        </button>
      </header>

      {loading && !benchmarks && (
        <div className="ablation-loading-card" role="status">
          <LoaderCircle aria-hidden="true" className="score-upload-spinner" size={18} />
          Loading 50-chorale benchmark data…
        </div>
      )}
      {error && !benchmarks && (
        <section className="ablation-error-card" role="alert">
          <div>
            <h2>Benchmark data could not be loaded</h2>
            <p>{error}</p>
          </div>
          <button className="ablation-action-button" onClick={onRetry} type="button">
            <RotateCw aria-hidden="true" size={14} />
            Retry
          </button>
        </section>
      )}

      {benchmarks && (
        <>
          <div className="ablation-context-strip">
            <span>50 held-out chorales per solver mode</span>
            <span>Bach 100 reference: {percentage(humanRate)} soft-rule rate</span>
            <span>Reference strict rejection: {percentage(human.strict_filter_rejection_rate ?? human.strict_rejection_rate)}</span>
          </div>

          <section className="ablation-section">
            <div className="ablation-section-heading">
              <div>
                <h2>5-Mode Comparison</h2>
                <p>NLL per beat, style-rule flexibility, and hard-guardrail feasibility.</p>
              </div>
            </div>
            <div className="ablation-table-wrap">
              <table className="ablation-table">
                <thead>
                  <tr>
                    <th>Solver mode</th>
                    <th>NLL / step</th>
                    <th>Soft-Rule Violation Rate</th>
                    <th>Hard Violations</th>
                    <th>Strict Rejection Rate</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((row) => (
                    <tr className={row.mode === "adaptive" ? "highlight" : ""} key={row.mode}>
                      <td>
                        <span className="ablation-mode-name">
                          <i style={{ background: MODE_COLORS[row.mode] }} />
                          {row.label}
                        </span>
                      </td>
                      <td className="mono">{fixed(row.nll)}</td>
                      <td className="mono">{percentage(row.soft)}</td>
                      <td className="mono">{percentage(row.hardViolations)}</td>
                      <td className="mono">{percentage(row.rejection)}</td>
                    </tr>
                  ))}
                  <tr className="ablation-reference-row">
                    <td>Bach 100-Chorale Reference</td>
                    <td className="mono">{fixed(human.mean_nll_per_step)}</td>
                    <td className="mono">{percentage(humanRate)}</td>
                    <td className="mono">—</td>
                    <td className="mono">{percentage(human.strict_filter_rejection_rate ?? human.strict_rejection_rate)}</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <p className="ablation-table-note">
              Solver hard-violation rates are derived from feasibility; the strict-rejection figure is reported for the Bach reference.
            </p>
          </section>

          <section className="ablation-section">
            <div className="ablation-section-heading">
              <div>
                <h2>Pareto Frontier</h2>
                <p>Musicality (NLL / step) vs. Soft-Rule Violation Rate. The dashed marker is the 6.62% Bach reference.</p>
              </div>
            </div>
            <div className="ablation-chart-panel">
              <ParetoPlot benchmarks={benchmarks} humanRate={humanRate} />
            </div>
          </section>

          {uncertaintyRows.length > 0 && (
            <section className="ablation-section">
              <div className="ablation-section-heading">
                <div>
                  <h2>Uncertainty Metric Validation</h2>
                  <p>AUROC scores on {benchmarks.uncertainty_validation?.test_split?.chorales_evaluated || 50} held-out chorales.</p>
                </div>
              </div>
              <div className="ablation-table-wrap">
                <table className="ablation-table uncertainty-table">
                  <thead>
                    <tr>
                      <th>Uncertainty signal</th>
                      <th>Chord-Error AUROC</th>
                      <th>Soft-Rule AUROC</th>
                      <th>Mean latency / chorale</th>
                    </tr>
                  </thead>
                  <tbody>
                    {uncertaintyRows.map((row) => (
                      <tr key={row.id}>
                        <td>{row.label}</td>
                        <td className="mono">{fixed(row.metrics.chord_error_auc, 3)}</td>
                        <td className="mono">{fixed(row.metrics.soft_violation_auc, 3)}</td>
                        <td className="mono">{fixed(row.metrics.mean_inference_runtime_ms_per_chorale, 2)} ms</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          <section aria-label="Mode comparator" className="ablation-section ablation-comparator">
            <div className="ablation-section-heading">
              <div>
                <h2>Mode Comparator</h2>
                <p>Generate both selected modes on the same Bach chorale. Lower NLL is more natural.</p>
              </div>
              <button
                className="ablation-action-button"
                disabled={comparisonLoading || !comparisonPresetId}
                onClick={() => void requestComparison()}
                type="button"
              >
                {comparisonLoading
                  ? <LoaderCircle aria-hidden="true" className="score-upload-spinner" size={14} />
                  : <RotateCw aria-hidden="true" size={14} />}
                {comparisonLoading ? "Comparing…" : "Compare Modes"}
              </button>
            </div>

            <div className="ablation-comparator-controls">
              <label>
                Chorale
                <select
                  aria-label="Comparison chorale"
                  onChange={(event) => setComparisonPresetId(event.target.value)}
                  value={comparisonPresetId}
                >
                  {presets.map((preset) => (
                    <option key={preset.id} value={preset.id}>
                      {preset.title} · {preset.num_beats} beats
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Baseline Mode (Mode A)
                <select
                  aria-label="Baseline Mode (Mode A)"
                  onChange={(event) => setModeA(event.target.value)}
                  value={modeA}
                >
                  {MODES.filter(([id]) => id !== "adaptive").map(([id, label]) => (
                    <option key={id} value={id}>{label}</option>
                  ))}
                </select>
              </label>
              <label>
                Target Mode (Mode B)
                <select
                  aria-label="Target Mode (Mode B)"
                  onChange={(event) => setModeB(event.target.value)}
                  value={modeB}
                >
                  {MODES.map(([id, label]) => (
                    <option key={id} value={id}>{label}</option>
                  ))}
                </select>
              </label>
            </div>

            {comparisonError ? (
              <div className="ablation-error-inline" role="alert">
                <span>{comparisonError}</span>
                <button
                  className="ablation-action-button"
                  onClick={() => void requestComparison()}
                  type="button"
                >
                  <RotateCw aria-hidden="true" size={14} />
                  Retry comparison
                </button>
              </div>
            ) : comparisonLoading && !comparison ? (
              <div className="ablation-loading-card" role="status">
                <LoaderCircle aria-hidden="true" className="score-upload-spinner" size={16} />
                Generating {modeALabel} and {modeBLabel} tracks…
              </div>
            ) : comparison ? (
              <>
                <div className="ablation-comparator-metrics">
                  {[{
                    key: "modeA",
                    label: modeALabel,
                    run: runA,
                    summary: summaryA,
                    softRate: softRateA,
                  }, {
                    key: "modeB",
                    label: modeBLabel,
                    run: runB,
                    summary: summaryB,
                    softRate: softRateB,
                  }].map(({ key, label, run, summary: runSummary, softRate }) => {
                    const selected = playingMode === key;
                    return (
                      <article
                        className={`ablation-comparator-mode${selected ? " playing" : ""}`}
                        key={key}
                      >
                        <div className="ablation-track-heading">
                          <div>
                            <h3>Mode {key === "modeA" ? "A" : "B"} · {label}</h3>
                            <span>{run.trace.length} beats</span>
                          </div>
                          <button
                            aria-label={`${selected ? "Stop" : "Play"} ${label}`}
                            aria-pressed={selected}
                            className={`ablation-track-button${selected ? " active" : ""}`}
                            onClick={() => void playTrack(key)}
                            type="button"
                          >
                            {selected ? <Square aria-hidden="true" size={13} /> : <Play aria-hidden="true" size={13} />}
                            {selected ? "Stop" : `Play ${label}`}
                          </button>
                        </div>
                        <ComparisonMetric
                          label="Musicality · NLL / step"
                          value={fixed(runSummary.mean_nll_per_step)}
                        />
                        <ComparisonMetric
                          label="Soft-Rule Violations"
                          value={`${softViolationCount(run)} · ${percentage(softRate)}`}
                        />
                        <ComparisonMetric
                          label="Hard Violations"
                          value={`${hardViolationCount(run) ?? "—"} · ${percentage(runSummary.hard_violation_rate)}`}
                        />
                      </article>
                    );
                  })}
                </div>

                <div className="ablation-differing-beats">
                  <div className="ablation-differing-heading">
                    <div>
                      <h3>Divergent Beats · {diffSteps.length} beats differ</h3>
                      <p>Select a beat to inspect the two SATB chords.</p>
                    </div>
                    {diffSteps.length > 0 && (
                      <button
                        className="ablation-action-button"
                        onClick={() => void playDifferingPhrase()}
                        type="button"
                      >
                        {playingMode === "phrase" ? <Square aria-hidden="true" size={13} /> : <Play aria-hidden="true" size={13} />}
                        {playingMode === "phrase" ? "Stop Phrase" : "Play Differing Phrase (A → B)"}
                      </button>
                    )}
                  </div>
                  <div aria-label="Divergent beats" className="ablation-diff-beats">
                    {diffSteps.length ? diffSteps.map((step) => (
                      <button
                        aria-pressed={selectedDiffStep === step}
                        className={selectedDiffStep === step ? "selected" : ""}
                        key={step}
                        onClick={() => setSelectedDiffStep(step)}
                        type="button"
                      >
                        Beat {step + 1}
                      </button>
                    )) : <span className="small-note">These modes produce the same chords on this chorale.</span>}
                  </div>
                  {phrasePhase && <p className="ablation-phase-badge" role="status">{phrasePhase}</p>}
                </div>

                {beatA && beatB && (
                  <div className="ablation-chord-preview">
                    <div className="ablation-chord-preview-heading">
                      <h3>Beat {selectedDiffStep + 1} · Chord Diff</h3>
                      <span>
                        {Number.isFinite(Number(beatB.uncertainty))
                          ? `${Math.round(Number(beatB.uncertainty) * 100)}% uncertain`
                          : "Uncertainty unavailable"}
                      </span>
                    </div>
                    <div className="ablation-chord-grid">
                      {COMPARISON_VOICES.map((voice) => {
                        const changed = changedVoices.includes(voice);
                        const noteA = beatA.note_names?.[voice] || noteName(beatA.chord?.[voice]);
                        const noteB = beatB.note_names?.[voice] || noteName(beatB.chord?.[voice]);
                        return (
                          <div className={`ablation-chord-voice${changed ? " changed" : ""}`} key={voice}>
                            <span>{VOICE_LABELS[voice]}{changed ? " · changed" : ""}</span>
                            <strong>{noteA} <i>→</i> {noteB}</strong>
                          </div>
                        );
                      })}
                    </div>
                    <p className="ablation-chord-explanation">
                      {beatB.explanation_card?.summary
                        || beatB.explanation
                        || "No mode-specific explanation was returned for this beat."}
                    </p>
                  </div>
                )}
              </>
            ) : (
              <div className="ablation-loading-card" role="status">
                <LoaderCircle aria-hidden="true" className="score-upload-spinner" size={16} />
                Preparing the selected mode comparison…
              </div>
            )}
            {playbackError && <p className="ablation-playback-error" role="alert">{playbackError}</p>}
          </section>
        </>
      )}
    </main>
  );
}
