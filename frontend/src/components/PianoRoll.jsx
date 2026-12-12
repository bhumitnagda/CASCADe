import { useEffect, useRef } from "react";
import { currentPlayheadSec } from "../audio/playheadClock.js";

const VOICE_LABELS = {
  S: "Soprano",
  A: "Alto",
  T: "Tenor",
  B: "Bass",
};
const VOICE_COLORS = [
  "var(--accent-primary)",
  "var(--status-success)",
  "var(--status-caution)",
  "var(--status-error)",
];

function TimedNoteEventRoll({
  noteEvents,
  voiceNames,
  totalDurationSec,
  playbackSec,
  playbackActive,
  audioVersion,
  selectedStep,
  onSelectStep,
  onSeek,
}) {
  const scrollRef = useRef(null);
  const gestureRef = useRef(null);
  const playheadRef = useRef(null);
  const suppressClickRef = useRef(false);
  const clickResetRef = useRef(null);
  useEffect(() => () => {
    if (clickResetRef.current !== null) window.clearTimeout(clickResetRef.current);
  }, []);
  useEffect(() => {
    const scrollElement = scrollRef.current;
    const eventElement = scrollElement?.querySelector(`[data-beat-step="${selectedStep}"]`);
    if (!scrollElement || !eventElement) return;
    const scrollBounds = scrollElement.getBoundingClientRect();
    const eventBounds = eventElement.getBoundingClientRect();
    if (eventBounds.left < scrollBounds.left) {
      scrollElement.scrollBy({ left: eventBounds.left - scrollBounds.left - 12, behavior: "smooth" });
    } else if (eventBounds.right > scrollBounds.right) {
      scrollElement.scrollBy({ left: eventBounds.right - scrollBounds.right + 12, behavior: "smooth" });
    }
  }, [noteEvents, selectedStep]);

  const voices = (voiceNames.length ? voiceNames : [...new Set(noteEvents.map((event) => event.voice))])
    .map((key, index) => ({
      key,
      label: VOICE_LABELS[key] || key,
      color: VOICE_COLORS[index % VOICE_COLORS.length],
    }));
  const ranges = Object.fromEntries(voices.map((voice) => {
    const pitches = noteEvents.flatMap((event) => (
      event.voice === voice.key
        ? [Number(event.midi), Number(event.active_midi ?? event.midi)]
        : []
    )).filter(Number.isFinite);
    return [
      voice.key,
      {
        min: pitches.length ? Math.min(...pitches) - 5 : 48,
        max: pitches.length ? Math.max(...pitches) + 5 : 84,
      },
    ];
  }));
  const duration = Math.max(
    Number(totalDurationSec) || 0,
    ...noteEvents.map((event) => Number(event.start_sec) + Number(event.duration_sec)),
    0.1,
  );
  const left = 102;
  const right = 18;
  const top = 32;
  const rowHeight = 48;
  const pixelsPerSecond = 52;
  const width = Math.max(900, left + right + duration * pixelsPerSecond);
  const height = top + rowHeight * voices.length + 28;
  const xForTime = (seconds) => left + Number(seconds) * pixelsPerSecond;
  const playbackSecRef = useRef(playbackSec);
  playbackSecRef.current = playbackSec;
  // The playhead is moved by requestAnimationFrame via a GPU-composited
  // transform, so playback never re-renders React on each frame.
  useEffect(() => {
    const node = playheadRef.current;
    if (!node) return undefined;
    let frame = 0;
    const place = () => {
      const seconds = playbackActive ? currentPlayheadSec() : playbackSecRef.current;
      node.style.transform = `translate3d(${xForTime(seconds)}px, 0, 0)`;
      if (playbackActive) frame = window.requestAnimationFrame(place);
    };
    place();
    return () => window.cancelAnimationFrame(frame);
  }, [playbackActive, playbackSec, pixelsPerSecond]);
  const tickSeconds = duration > 80 ? 8 : duration > 40 ? 4 : 2;
  const flaggedByStep = new Map();
  for (const event of noteEvents) {
    const previous = flaggedByStep.get(Number(event.step));
    if (event.is_flagged && (!previous || (event.accepted && !previous.accepted))) {
      flaggedByStep.set(Number(event.step), event);
    }
  }
  const targetTimeAt = (clientX) => {
    const svg = scrollRef.current?.querySelector(".piano-roll-svg");
    const bounds = svg?.getBoundingClientRect();
    if (!bounds || bounds.width <= 0) return 0;
    const contentX = (clientX - bounds.left) * width / bounds.width;
    return Math.max(0, Math.min(duration, (contentX - left) / pixelsPerSecond));
  };
  const suppressPointerClick = () => {
    suppressClickRef.current = true;
    if (clickResetRef.current !== null) window.clearTimeout(clickResetRef.current);
    clickResetRef.current = window.setTimeout(() => {
      suppressClickRef.current = false;
      clickResetRef.current = null;
    }, 500);
  };
  const finishScrub = (event, shouldPlay = false) => {
    const targetSec = targetTimeAt(event.clientX);
    const gesture = gestureRef.current;
    gestureRef.current = null;
    if (!gesture?.dragged && gesture?.step != null) onSelectStep?.(gesture.step);
    suppressPointerClick();
    onSeek?.(targetSec, {
      continuePlayback: !shouldPlay && playbackActive,
      play: shouldPlay,
    });
  };
  const onPointerDown = (event) => {
    if (event.button !== 0) return;
    const noteTarget = event.target instanceof Element
      ? event.target.closest("[data-beat-step]")
      : null;
    const step = noteTarget ? Number(noteTarget.getAttribute("data-beat-step")) : null;
    gestureRef.current = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      step: Number.isInteger(step) ? step : null,
      dragged: false,
    };
    event.currentTarget.setPointerCapture(event.pointerId);
  };
  const onPointerMove = (event) => {
    const gesture = gestureRef.current;
    if (!gesture || gesture.pointerId !== event.pointerId) return;
    if (
      !gesture.dragged
      && Math.hypot(event.clientX - gesture.startX, event.clientY - gesture.startY) >= 4
    ) {
      gesture.dragged = true;
    }
    if (gesture.dragged) onSeek?.(targetTimeAt(event.clientX), { preview: true });
  };
  const onPointerUp = (event) => {
    if (gestureRef.current?.pointerId !== event.pointerId) return;
    finishScrub(event);
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
  };
  const onDoubleClick = (event) => {
    const noteTarget = event.target instanceof Element
      ? event.target.closest("[data-beat-step]")
      : null;
    if (noteTarget) {
      const step = Number(noteTarget.getAttribute("data-beat-step"));
      if (Number.isInteger(step)) onSelectStep?.(step);
    }
    onSeek?.(targetTimeAt(event.clientX), { play: true });
  };

  return (
    <div aria-label={`${voices.length}-voice source-timed piano roll`} className="piano-roll-wrap long-score" ref={scrollRef}>
      <div className="piano-roll-legend">
        <span><i className="studio-legend-clean" />Clean Notes (dimmed)</span>
        <span><i className="studio-legend-original" />Suspicious Original (Blue)</span>
        <span><i className="studio-legend-fixed" />Proposed Fix (Green)</span>
      </div>
      <svg
        aria-label="Source-timed note events"
        className="piano-roll-svg"
        onClickCapture={(event) => {
          if (!suppressClickRef.current) return;
          event.preventDefault();
          event.stopPropagation();
          suppressClickRef.current = false;
          if (clickResetRef.current !== null) {
            window.clearTimeout(clickResetRef.current);
            clickResetRef.current = null;
          }
        }}
        onDoubleClick={onDoubleClick}
        onPointerCancel={(event) => {
          if (gestureRef.current?.pointerId === event.pointerId) {
            gestureRef.current = null;
            onSeek?.(playbackSec, { preview: true });
          }
        }}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        role="img"
        style={{ cursor: "pointer", touchAction: "none", width: `${width}px` }}
        viewBox={`0 0 ${width} ${height}`}
      >
        {Array.from({ length: Math.ceil(duration / tickSeconds) + 1 }, (_, index) => {
          const second = index * tickSeconds;
          const x = xForTime(second);
          return (
            <g key={`time-${second}`}>
              <rect
                fill="transparent"
                height={height}
                width={Math.max(1, tickSeconds * pixelsPerSecond)}
                x={Math.max(left, x - tickSeconds * pixelsPerSecond / 2)}
                y="0"
              />
              <line stroke="var(--border-subtle)" strokeWidth="1" x1={x} x2={x} y1={top - 8} y2={height - 8} />
              <text className="note-label" fill="var(--text-secondary)" fontSize="8" textAnchor="middle" x={x} y="12">
                {second}s
              </text>
            </g>
          );
        })}
        {voices.map((voice, row) => {
          const rowY = top + row * rowHeight;
          return (
            <g key={voice.key}>
              <text fill="var(--text-secondary)" fontSize="11" x="0" y={rowY + 27}>
                {voice.label}
              </text>
              <line stroke="var(--border-subtle)" strokeWidth="1" x1={left} x2={width - right} y1={rowY + rowHeight} y2={rowY + rowHeight} />
            </g>
          );
        })}
        {[...flaggedByStep.values()].map((event) => {
          const x = xForTime(event.start_sec);
          const eventWidth = Math.max(20, Number(event.duration_sec) * pixelsPerSecond - 2);
          const columnWidth = Math.max(eventWidth + 16, 32);
          const label = event.suggested_note_name
            && Number(event.suggested_midi) !== Number(event.midi)
            ? `${event.note_name} → ${event.suggested_note_name}`
            : "! Defect";
          const badge = `! M${event.measure ?? "—"}·B${event.beat ?? Number(event.step) + 1}`;
          const fixedIsActive = audioVersion === "fixed"
            && event.accepted === true
            && Number(event.active_midi) !== Number(event.midi);
          const markerColor = fixedIsActive ? "#81C995" : "#8AB4F8";
          const markerStroke = fixedIsActive ? "#81C995" : "#8AB4F8";
          return (
            <g
              className="piano-defect-marker"
              data-beat-step={Number.isInteger(event.step) ? event.step : undefined}
              key={`flag-${event.step}`}
              onClick={() => {
                onSelectStep?.(Number(event.step));
                onSeek?.(Number(event.start_sec));
              }}
              role="button"
              tabIndex="0"
            >
              <rect
                fill={markerColor}
                fillOpacity="0.16"
                height={height - top + 8}
                width={columnWidth}
                x={x - 8}
                y={top - 8}
              />
              <line
                stroke={markerStroke}
                strokeDasharray="4 3"
                strokeWidth="1.5"
                x1={x}
                x2={x}
                y1={top - 8}
                y2={height - 8}
              />
              <rect
                className="piano-defect-pin"
                fill={markerColor}
                height="17"
                rx="5"
                width={Math.max(62, badge.length * 5.3)}
                x={Math.min(x, width - Math.max(62, badge.length * 5.3) - 4)}
                y="1"
              />
              <text
                fill="#131314"
                fontSize="8"
                fontWeight="700"
                x={Math.min(x, width - Math.max(62, badge.length * 5.3) - 4) + 5}
                y="12"
              >
                {badge}
              </text>
              <rect
                fill="#131314"
                height="18"
                rx="6"
                stroke={markerStroke}
                width={Math.max(56, label.length * 6.1)}
                x={x - 4}
                y={top - 23}
              />
              <text fill="#FFFFFF" fontSize="8" fontWeight="700" x={x + 2} y={top - 11}>
                {label}
              </text>
            </g>
          );
        })}
        {noteEvents.map((event, index) => {
          const voiceIndex = voices.findIndex((voice) => voice.key === event.voice);
          if (voiceIndex < 0) return null;
          const originalMidi = Number(event.midi);
          const fixedMidi = Number(event.active_midi ?? event.suggested_midi ?? event.midi);
          if (!Number.isFinite(originalMidi) || !Number.isFinite(fixedMidi)) return null;
          const { min, max } = ranges[event.voice];
          const rowY = top + voiceIndex * rowHeight;
          const pitchY = (midi) => rowY + 31 - Math.max(
            0,
            Math.min(1, (midi - min) / Math.max(max - min, 1)),
          ) * 20;
          const startX = xForTime(event.start_sec);
          const proposedMidi = Number(event.suggested_midi);
          const proposedFix = event.is_flagged
            && event.suggested_midi != null
            && proposedMidi !== originalMidi;
          const noteWidth = Math.max(event.is_flagged ? 20 : 4, Number(event.duration_sec) * pixelsPerSecond - 2);
          const noteHeight = event.is_flagged ? 14 : 8;
          const selected = Number(event.step) === Number(selectedStep);
          const eventStart = Number(event.start_sec);
          const eventEnd = eventStart + Number(event.duration_sec);
          const isPlaying = playbackActive
            && Number.isFinite(eventStart)
            && playbackSec >= eventStart
            && playbackSec < eventEnd;
          const onSelect = () => {
            if (Number.isInteger(event.step)) onSelectStep?.(event.step);
          };
          const fixedIsActive = audioVersion === "fixed"
            && event.accepted === true
            && fixedMidi !== originalMidi;
          const activeMidi = fixedIsActive ? fixedMidi : originalMidi;
          const ghostMidi = fixedIsActive ? originalMidi : proposedMidi;
          const activeColor = fixedIsActive ? "#81C995" : "#8AB4F8";
          const ghostColor = fixedIsActive ? "#8AB4F8" : "#81C995";
          return (
            <g
              aria-label={`${event.voice} ${event.note_name}, measure ${event.measure}, beat ${event.beat}`}
              className="piano-beat"
              data-beat-step={Number.isInteger(event.step) ? event.step : undefined}
              key={event.id || index}
              onClick={onSelect}
              onKeyDown={(keyboardEvent) => {
                if (keyboardEvent.key === "Enter" || keyboardEvent.key === " ") {
                  keyboardEvent.preventDefault();
                  onSelect();
                }
              }}
              role={Number.isInteger(event.step) ? "button" : undefined}
              tabIndex={Number.isInteger(event.step) ? 0 : undefined}
            >
              {proposedFix && (
                <>
                  <line
                    stroke={audioVersion === "fixed" ? "#81C995" : "#8AB4F8"}
                    strokeWidth="2"
                    x1={startX + noteWidth / 2}
                    x2={startX + noteWidth / 2}
                    y1={pitchY(originalMidi)}
                    y2={pitchY(fixedMidi)}
                  />
                  <rect
                    className="piano-note-ghost"
                    height={noteHeight}
                    rx="4"
                    width={noteWidth}
                    x={startX}
                    y={pitchY(ghostMidi)}
                    fill={ghostColor}
                    opacity="0.58"
                    stroke={audioVersion === "fixed" ? "#8AB4F8" : "#81C995"}
                    strokeDasharray="4 3"
                    strokeWidth="2"
                  />
                </>
              )}
              <rect
                className={`piano-note${isPlaying ? " piano-note-playing" : ""}`}
                fill={event.is_flagged ? activeColor : "#59616B"}
                height={noteHeight}
                opacity={event.is_flagged ? (selected ? 1 : 0.96) : 0.4}
                rx="4"
                stroke={event.is_flagged ? "#E3E3E3" : "none"}
                strokeWidth={event.is_flagged ? 2.5 : 0}
                width={noteWidth}
                x={startX}
                y={pitchY(activeMidi) - (event.is_flagged ? 2 : 0)}
              />
              {noteWidth > (event.is_flagged ? 19 : 32) && (
                <text fill="#131314" fontSize={event.is_flagged ? "8" : "7"} fontWeight={event.is_flagged ? "700" : "400"} textAnchor="middle" x={startX + noteWidth / 2} y={pitchY(activeMidi) + (event.is_flagged ? 7 : 6)}>
                  {audioVersion === "original" ? event.note_name : event.active_note_name || event.suggested_note_name || event.note_name}
                </text>
              )}
            </g>
          );
        })}
        <g className="piano-roll-playhead-group" ref={playheadRef}>
          <line
            className="piano-roll-playhead"
            stroke="#8AB4F8"
            strokeWidth="2"
            x1={0}
            x2={0}
            y1={top - 8}
            y2={height - 8}
          />
          <path
            aria-label="Playback playhead"
            aria-valuemax={duration}
            aria-valuemin={0}
            aria-valuenow={playbackSec}
            className="piano-roll-playhead-handle"
            d="M-7 15 H7 L0 24 Z"
            fill="#8AB4F8"
            role="slider"
            onKeyDown={(event) => {
              const step = event.key === "ArrowLeft" ? -0.1 : event.key === "ArrowRight" ? 0.1 : 0;
              const target = event.key === "Home"
                ? 0
                : event.key === "End"
                  ? duration
                  : Math.max(0, Math.min(duration, playbackSec + step));
              if (step === 0 && event.key !== "Home" && event.key !== "End") return;
              event.preventDefault();
              onSeek?.(target, { continuePlayback: playbackActive });
            }}
            tabIndex={0}
            stroke="#131314"
            strokeWidth="1"
          />
        </g>
      </svg>
    </div>
  );
}

export default function PianoRoll({
  trace = [],
  voiceNames = ["S", "A", "T", "B"],
  originalBeats = [],
  changedSteps = [],
  selectedStep = 0,
  playingStep = null,
  onSelectStep,
  diffSteps = [],
  noteEvents = [],
  totalDurationSec = 0,
  playbackSec = 0,
  playbackActive = false,
  audioVersion = "fixed",
  onSeek,
}) {
  const scrollRef = useRef(null);
  useEffect(() => {
    const scrollElement = scrollRef.current;
    const beatElement = scrollElement?.querySelector(`[data-beat-step="${selectedStep}"]`);
    if (!scrollElement || !beatElement) return;
    const scrollBounds = scrollElement.getBoundingClientRect();
    const beatBounds = beatElement.getBoundingClientRect();
    if (beatBounds.left < scrollBounds.left) {
      scrollElement.scrollBy({ left: beatBounds.left - scrollBounds.left - 12, behavior: "smooth" });
    } else if (beatBounds.right > scrollBounds.right) {
      scrollElement.scrollBy({ left: beatBounds.right - scrollBounds.right + 12, behavior: "smooth" });
    }
  }, [selectedStep, trace.length]);
  if (noteEvents.length) {
    return (
      <TimedNoteEventRoll
        audioVersion={audioVersion}
        noteEvents={noteEvents}
        onSelectStep={onSelectStep}
        playbackActive={playbackActive}
        playbackSec={playbackSec}
        selectedStep={selectedStep}
        totalDurationSec={totalDurationSec}
        voiceNames={voiceNames}
        onSeek={onSeek}
      />
    );
  }
  if (!trace.length) {
    return <div className="small-note">Generate or upload a score to see its voices.</div>;
  }
  const voices = (voiceNames.length ? voiceNames : Object.keys(trace[0]?.chord || {}))
    .map((key, index) => ({
      key,
      label: VOICE_LABELS[key] || key,
      color: VOICE_COLORS[index % VOICE_COLORS.length],
    }));
  const voiceRanges = Object.fromEntries(voices.map((voice) => {
    let min = Infinity;
    let max = -Infinity;
    for (const beat of trace) {
      const midi = Number(beat.chord?.[voice.key]);
      if (!Number.isFinite(midi)) continue;
      min = Math.min(min, midi);
      max = Math.max(max, midi);
    }
    return [voice.key, { min: min - 5, max: max + 5 }];
  }));
  const longScore = trace.length > 24;
  const left = 102;
  const right = 18;
  const top = 27;
  const rowHeight = 48;
  const height = top + rowHeight * voices.length + 8;
  const width = longScore
    ? Math.max(900, left + right + trace.length * 42)
    : 900;
  const beatWidth = (width - left - right) / trace.length;
  const divergent = new Set(diffSteps);
  const changed = new Set(changedSteps);

  return (
    <div
      aria-label={`${voices.length}-voice piano roll`}
      className={`piano-roll-wrap ${longScore ? "long-score" : ""}`}
      ref={scrollRef}
    >
      {originalBeats.length > 0 && (
        <div className="piano-roll-legend">
          <span><i className="piano-legend-ghost" />Original (Faulty)</span>
          <span><i className="piano-legend-fixed" />CASCADe Fixed</span>
        </div>
      )}
      <svg
        aria-label={`${trace.length}-beat score piano roll`}
        className="piano-roll-svg"
        role="img"
        style={{ width: longScore ? `${width}px` : "100%" }}
        viewBox={`0 0 ${width} ${height}`}
      >
        {voices.map((voice, row) => {
          const rowY = top + row * rowHeight;
          return (
            <g key={voice.key}>
              <text fill="var(--text-secondary)" fontSize="11" x="0" y={rowY + 27}>
                {voice.label}
              </text>
              <line
                stroke="var(--border-subtle)"
                strokeWidth="1"
                x1={left}
                x2={width - right}
                y1={rowY + rowHeight}
                y2={rowY + rowHeight}
              />
            </g>
          );
        })}
        {trace.map((beat, index) => {
          const original = originalBeats[index];
          const x = left + index * beatWidth;
          const isChanged = changed.has(index)
            || voices.some((voice) => original?.chord?.[voice.key] !== undefined
              && Number(original.chord[voice.key]) !== Number(beat.chord?.[voice.key]));
          const isRelaxed = (beat.soft_violations?.length || divergent.has(index));
          const isSelected = selectedStep === index;
          const isPlaying = playingStep === index;
          return (
            <g
              aria-label={`Beat ${index + 1}${isChanged ? ", repair proposed" : ""}`}
              className="piano-beat"
              data-beat-step={index}
              key={index}
              onClick={() => onSelectStep?.(index)}
              onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault();
                  onSelectStep?.(index);
                }
              }}
              role="button"
              tabIndex={0}
            >
              <rect
                className="beat-focus"
                fill={isSelected ? "rgba(138, 180, 248, 0.1)" : "transparent"}
                height={height - top + 2}
                rx="4"
                stroke={isPlaying ? "var(--accent-primary)" : isRelaxed ? "rgba(253, 214, 99, 0.38)" : "transparent"}
                strokeWidth={isPlaying || isRelaxed ? 1 : 0}
                width={Math.max(beatWidth - 1, 1)}
                x={x + 0.5}
                y={top - 15}
              />
              <text
                className="beat-index"
                fill={isSelected ? "var(--accent-primary)" : "var(--text-secondary)"}
                fontSize="9"
                textAnchor="middle"
                x={x + beatWidth / 2}
                y="9"
              >
                {index + 1}
              </text>
              {isRelaxed && (
                <circle
                  cx={x + beatWidth / 2}
                  cy="18"
                  fill="var(--status-caution)"
                  r="2.5"
                />
              )}
              {voices.map((voice, row) => {
                const midi = Number(beat.chord?.[voice.key]);
                if (!Number.isFinite(midi)) return null;
                const rowY = top + row * rowHeight;
                const { min, max } = voiceRanges[voice.key];
                const normalized = Math.max(0, Math.min(1, (midi - min) / Math.max(max - min, 1)));
                const noteY = rowY + 31 - normalized * 17;
                const noteWidth = Math.max(Math.min(beatWidth - 5, 37), 3);
                const originalMidi = Number(original?.chord?.[voice.key]);
                const hasGhost = originalBeats.length > 0
                  && Number.isFinite(originalMidi)
                  && originalMidi !== midi;
                const ghostY = rowY + 31 - Math.max(0, Math.min(1, (originalMidi - min) / Math.max(max - min, 1))) * 17;
                return (
                  <g key={voice.key}>
                    {hasGhost && (
                      <rect
                        className="piano-note-ghost"
                        height="10"
                        rx="4"
                        width={noteWidth}
                        x={x + (beatWidth - noteWidth) / 2}
                        y={ghostY}
                      />
                    )}
                    <rect
                      className="piano-note"
                      fill={hasGhost ? "var(--accent-primary)" : isRelaxed ? "var(--status-caution)" : voice.color}
                      height="10"
                      opacity={isSelected ? 1 : 0.84}
                      rx="4"
                      width={noteWidth}
                      x={x + (beatWidth - noteWidth) / 2}
                      y={noteY}
                    />
                    {beatWidth > 31 && (
                      <text
                        className="note-label"
                        fill="var(--bg-canvas)"
                        fontSize="7"
                        textAnchor="middle"
                        x={x + beatWidth / 2}
                        y={noteY + 7}
                      >
                        {beat.note_names?.[voice.key] || midi}
                      </text>
                    )}
                  </g>
                );
              })}
              {beatWidth > 34 && Number(beat.hard_guardrails?.blocked_candidates) > 0 && (
                <text
                  fill="var(--text-secondary)"
                  fontSize="7"
                  textAnchor="middle"
                  x={x + beatWidth / 2}
                  y={height - 2}
                >
                  ×{beat.hard_guardrails.blocked_candidates} cut
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
