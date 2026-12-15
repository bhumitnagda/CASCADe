import { forwardRef, useCallback, useEffect, useImperativeHandle, useRef, useState } from "react";
import { SkipBack } from "lucide-react";
import * as Tone from "tone";
import {
  PLAYBACK_INSTRUMENTS,
  ensureSamplerReady,
  playMagnifyDefect,
  playNoteEvents,
} from "../audio/satbPlayer.js";

const EMPTY_NOTE_EVENTS = [];

function formatTime(seconds) {
  const total = Math.max(0, Math.floor(Number(seconds) || 0));
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
}

const AudioTransport = forwardRef(function AudioTransport({
  trace = [],
  onBeatChange,
  resetKey,
  compact = false,
  loopWindow = null,
  soloChangedVoice = false,
  diffVoicesByStep = {},
  audioVersion = "fixed",
  onAudioVersionChange,
  bpm = 92,
  noteEvents = EMPTY_NOTE_EVENTS,
  totalDurationSec = 0,
  issueWindow = null,
  loopIssueRequest = 0,
  magnifyIssueRequest = 0,
  focusStep = 0,
  magnifyPhase = null,
  onMagnifyRequestHandled,
  onMagnifyPhaseChange,
  onMagnifyStart,
  onPlaybackStateChange,
  onPlaybackTime,
  mutedVoices,
  soloVoices,
  studio = false,
}, ref) {
  const [playing, setPlaying] = useState(false);
  const [loop, setLoop] = useState(false);
  const [cursor, setCursor] = useState(0);
  const [volume, setVolume] = useState(-12);
  const [speed, setSpeed] = useState(1);
  const [instrument, setInstrument] = useState("piano");
  const [playbackSec, setPlaybackSec] = useState(0);
  const [playbackNotice, setPlaybackNotice] = useState("");
  const [loadingSamples, setLoadingSamples] = useState(false);
  const synthRef = useRef(null);
  const playbackControllerRef = useRef(null);
  const playbackRequestRef = useRef(0);
  const handledLoopIssueRequestRef = useRef(loopIssueRequest);
  const handledMagnifyIssueRequestRef = useRef(magnifyIssueRequest);
  const timerRef = useRef(null);
  const playingRef = useRef(false);
  const loopRef = useRef(loop);
  const traceRef = useRef(trace);
  const onBeatChangeRef = useRef(onBeatChange);
  const onAudioVersionChangeRef = useRef(onAudioVersionChange);
  const onPlaybackTimeRef = useRef(onPlaybackTime);
  const audioVersionRef = useRef(audioVersion);
  const instrumentRef = useRef(instrument);
  const speedRef = useRef(speed);
  const bpmRef = useRef(bpm);
  const loopWindowRef = useRef(loopWindow);
  const soloChangedVoiceRef = useRef(soloChangedVoice);
  const diffVoicesByStepRef = useRef(diffVoicesByStep);
  const loopAnchorRef = useRef(null);
  const noteEventsRef = useRef(noteEvents);
  const playbackSecRef = useRef(0);
  const pausedAtRef = useRef(0);
  const playbackPausedRef = useRef(false);
  const issueStartSec = Number(issueWindow?.[0] ?? 0);
  const issueEndSec = Number(issueWindow?.[1] ?? 0);
  const mutedVoicesRef = useRef(mutedVoices || new Set());
  const soloVoicesRef = useRef(soloVoices || new Set());

  traceRef.current = trace;
  noteEventsRef.current = noteEvents;
  loopRef.current = loop;
  onBeatChangeRef.current = onBeatChange;
  onAudioVersionChangeRef.current = onAudioVersionChange;
  onPlaybackTimeRef.current = onPlaybackTime;
  audioVersionRef.current = audioVersion;
  instrumentRef.current = instrument;
  playbackSecRef.current = playbackSec;
  speedRef.current = speed;
  bpmRef.current = bpm;
  loopWindowRef.current = loopWindow;
  soloChangedVoiceRef.current = soloChangedVoice;
  diffVoicesByStepRef.current = diffVoicesByStep;
  mutedVoicesRef.current = mutedVoices || new Set();
  soloVoicesRef.current = soloVoices || new Set();

  const stop = useCallback(() => {
    playbackRequestRef.current += 1;
    playingRef.current = false;
    loopAnchorRef.current = null;
    loopRef.current = false;
    if (timerRef.current) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    setLoadingSamples(false);
    playbackControllerRef.current?.stop();
    playbackControllerRef.current = null;
    synthRef.current?.releaseAll();
    setPlaying(false);
    setLoop(false);
    onMagnifyPhaseChange?.(null);
    onPlaybackStateChange?.(false);
  }, [onMagnifyPhaseChange, onPlaybackStateChange]);

  const pause = useCallback(() => {
    if (!playingRef.current) return;
    pausedAtRef.current = playbackSecRef.current;
    playbackPausedRef.current = true;
    loopRef.current = false;
    setLoop(false);
    const controller = playbackControllerRef.current;
    if (controller?.pause) controller.pause();
    else controller?.stop?.();
    playingRef.current = false;
    setPlaying(false);
    onPlaybackStateChange?.(false);
  }, [onPlaybackStateChange]);

  const startNotePlayback = useCallback(async (
    shouldLoop = false,
    startAtOverride = null,
    versionOverride = null,
  ) => {
    const events = noteEventsRef.current;
    if (!events.length) return;
    playbackControllerRef.current?.stop();
    playbackControllerRef.current = null;
    playbackRequestRef.current += 1;
    const requestSequence = playbackRequestRef.current;
    const resumeAt = shouldLoop
      ? issueStartSec
      : startAtOverride != null
        ? Math.max(0, Number(startAtOverride) || 0)
        : playbackPausedRef.current
          ? pausedAtRef.current
          : 0;
    const selectedInstrument = instrumentRef.current;
    const selectedVersion = versionOverride || audioVersionRef.current;
    playbackPausedRef.current = false;
    setPlaybackNotice("");
    setLoadingSamples(true);
    setLoop(shouldLoop);
    loopRef.current = shouldLoop;
    setPlaybackSec(shouldLoop ? issueStartSec : resumeAt);
    playbackSecRef.current = shouldLoop ? issueStartSec : resumeAt;
    playingRef.current = true;
    setPlaying(true);
    onPlaybackStateChange?.(true);
    try {
      const controller = await playNoteEvents(events, {
        instrument: selectedInstrument,
        version: selectedVersion,
        startSec: shouldLoop ? issueStartSec : resumeAt,
        endSec: shouldLoop ? issueEndSec : totalDurationSec || undefined,
        loop: shouldLoop,
        mutedVoices: mutedVoicesRef.current,
        soloVoices: soloVoicesRef.current,
        onLoading: (isLoading) => {
          if (playbackRequestRef.current === requestSequence) {
            setLoadingSamples(isLoading);
          }
        },
        onTimeUpdate: (seconds) => {
          setPlaybackSec(seconds);
          playbackSecRef.current = seconds;
          onPlaybackTimeRef.current?.(seconds);
          const currentEvent = noteEventsRef.current
            .filter((event) => (
              Number(event.start_sec) <= seconds
              && Number(event.start_sec) + Number(event.duration_sec) > seconds
              && Number.isInteger(event.step)
            ))
            .sort((left, right) => Number(right.start_sec) - Number(left.start_sec))[0];
          if (currentEvent) onBeatChangeRef.current?.(currentEvent.step);
        },
        onStop: () => {
          if (playbackRequestRef.current !== requestSequence) return;
          playbackControllerRef.current = null;
          playingRef.current = false;
          setPlaying(false);
          setLoop(false);
          loopRef.current = false;
          onPlaybackStateChange?.(false);
        },
        onFallback: () => {
          setPlaybackNotice("Local samples could not load; using the warm synth fallback.");
        },
      });

      if (playbackRequestRef.current !== requestSequence) {
        controller.stop();
        return;
      }
      playbackControllerRef.current = controller;
      if (playbackPausedRef.current || !playingRef.current) controller.pause?.();
    } catch (error) {
      if (playbackRequestRef.current === requestSequence) {
        setLoadingSamples(false);
        playingRef.current = false;
        setPlaying(false);
        setLoop(false);
        onPlaybackStateChange?.(false);
        setPlaybackNotice(`Playback could not start: ${error.message}`);
      }
    }
  }, [
    issueEndSec,
    issueStartSec,
    onPlaybackStateChange,
    stop,
    totalDurationSec,
  ]);

  const toggleLoopIssue = useCallback(() => {
    if (!issueWindow || issueEndSec <= issueStartSec) {
      setPlaybackNotice("Select an issue with a source-timed note to loop it.");
      return;
    }
    if (playingRef.current && loopRef.current) {
      stop();
      return;
    }
    void startNotePlayback(true);
  }, [issueEndSec, issueStartSec, issueWindow, startNotePlayback, stop]);

  const startMagnifyPlayback = useCallback(() => {
    const events = noteEventsRef.current;
    if (!events.length) return;
    if (issueEndSec <= issueStartSec) {
      setPlaybackNotice("Select an issue with a source-timed note to magnify it.");
      return;
    }
    stop();
    const requestId = playbackRequestRef.current;
    setPlaybackNotice("");
    setLoadingSamples(true);
    setLoop(false);
    setPlaybackSec(issueStartSec);
    playingRef.current = true;
    setPlaying(true);
    onPlaybackStateChange?.(true);
    onMagnifyStart?.(Number(focusStep));
    const controller = playMagnifyDefect(events, {
      instrument: instrumentRef.current,
      startSec: issueStartSec,
      endSec: issueEndSec,
      focusStep: Number(focusStep),
      onPhaseChange: (phase) => {
        if (playbackRequestRef.current === requestId) {
          onMagnifyPhaseChange?.(phase);
        }
      },
      onLoading: (isLoading) => {
        if (playbackRequestRef.current === requestId) {
          setLoadingSamples(isLoading);
        }
      },
      onFallback: () => {
        if (playbackRequestRef.current === requestId) {
          setPlaybackNotice("Local samples could not load; using the warm synth fallback.");
        }
      },
      onTimeUpdate: (seconds) => {
        if (playbackRequestRef.current !== requestId) return;
        setPlaybackSec(seconds);
        onPlaybackTimeRef.current?.(seconds);
        const currentEvent = noteEventsRef.current
          .filter((event) => (
            Number(event.start_sec) <= seconds
            && Number(event.start_sec) + Number(event.duration_sec) > seconds
            && Number.isInteger(event.step)
          ))
          .sort((left, right) => Number(right.start_sec) - Number(left.start_sec))[0];
        if (currentEvent) onBeatChangeRef.current?.(currentEvent.step);
      },
      onStop: () => {
        if (playbackRequestRef.current !== requestId) return;
        playbackControllerRef.current = null;
        playingRef.current = false;
        setPlaying(false);
        setLoop(false);
        setLoadingSamples(false);
        onPlaybackStateChange?.(false);
        onMagnifyPhaseChange?.(null);
      },
    });

    playbackControllerRef.current = controller;
    void controller.finished.catch((error) => {
      if (playbackRequestRef.current !== requestId) return;
      setPlaybackNotice(`Magnify Defect could not start: ${error.message}`);
      playbackControllerRef.current = null;
      playingRef.current = false;
      setPlaying(false);
      setLoadingSamples(false);
      onPlaybackStateChange?.(false);
      onMagnifyPhaseChange?.(null);
    });
  }, [
    focusStep,
    issueEndSec,
    issueStartSec,
    onBeatChangeRef,
    onMagnifyPhaseChange,
    onMagnifyStart,
    onPlaybackStateChange,
    stop,
  ]);

  useEffect(() => {
    stop();
    setCursor(0);
    pausedAtRef.current = 0;
    playbackPausedRef.current = false;
    return stop;
  }, [resetKey, stop]);

  useEffect(() => {
    if (!noteEvents.length) return;
    void ensureSamplerReady(instrument).catch((error) => {
      console.error(`Could not prepare the ${instrument} sampler.`, error);
    });
  }, [instrument, noteEvents.length]);

  useEffect(() => {
    if (loopIssueRequest === handledLoopIssueRequestRef.current) return;
    handledLoopIssueRequestRef.current = loopIssueRequest;
    toggleLoopIssue();
  }, [loopIssueRequest, toggleLoopIssue]);

  useEffect(() => {
    if (
      !magnifyIssueRequest
      || magnifyIssueRequest === handledMagnifyIssueRequestRef.current
    ) return;
    handledMagnifyIssueRequestRef.current = magnifyIssueRequest;
    onMagnifyRequestHandled?.(magnifyIssueRequest);
    startMagnifyPlayback();
  }, [magnifyIssueRequest, onMagnifyRequestHandled, startMagnifyPlayback]);

  useEffect(() => {
    if (synthRef.current) synthRef.current.volume.value = volume;
  }, [volume]);

  useEffect(() => () => {
    stop();
    synthRef.current?.dispose();
    synthRef.current = null;
  }, []);

  const playBeat = (requestedIndex) => {
    const beats = traceRef.current;
    if (!playingRef.current || !beats.length) return;
    let index = requestedIndex;
    const configuredRange = loopWindowRef.current;
    const range = loopAnchorRef.current !== null && configuredRange
      ? [
        loopAnchorRef.current,
        Math.min(traceRef.current.length - 1, loopAnchorRef.current + configuredRange[1] - configuredRange[0]),
      ]
      : configuredRange;
    if (loopRef.current && range && index > range[1]) index = range[0];
    if (index >= beats.length) {
      if (loopRef.current) index = 0;
      else {
        stop();
        return;
      }
    }
    const beat = beats[index];
    const changedVoices = diffVoicesByStepRef.current[index] || [];
    const entries = Object.entries(beat.chord || {});
    const notes = entries
      .filter(([voice]) => {
        const solos = soloVoicesRef.current;
        if (solos.size > 0) return solos.has(voice);
        if (mutedVoicesRef.current.has(voice)) return false;
        return !soloChangedVoiceRef.current || changedVoices.includes(voice);
      })
      .map(([, midi]) => Tone.Frequency(Number(midi), "midi").toNote());
    if (notes.length) synthRef.current?.triggerAttackRelease(notes, "8n", undefined, 0.72);
    setCursor(index);
    onBeatChangeRef.current?.(index);
    timerRef.current = window.setTimeout(
      () => playBeat(index + 1),
      (60000 / Math.max(1, Number(bpmRef.current) || 92)) / speedRef.current,
    );
  };

  const start = async () => {
    const beats = traceRef.current;
    if (!beats.length) return;
    await Tone.start();
    if (!synthRef.current) {
      synthRef.current = new Tone.PolySynth(Tone.Synth, {
        oscillator: { type: "triangle" },
        envelope: { attack: 0.025, decay: 0.22, sustain: 0.3, release: 0.5 },
      }).toDestination();
      synthRef.current.volume.value = volume;
    }
    if (!playingRef.current) {
      const range = loopWindowRef.current;
      loopAnchorRef.current = range ? range[0] : null;
      const startAt = range && (cursor < range[0] || cursor > range[1])
        ? range[0]
        : cursor;
      playingRef.current = true;
      setPlaying(true);
      onPlaybackStateChange?.(true);
      playBeat(Math.min(startAt, beats.length - 1));
    }
  };

  const pauseGeneric = () => {
    if (!playingRef.current) return;
    playingRef.current = false;
    if (timerRef.current) window.clearTimeout(timerRef.current);
    timerRef.current = null;
    synthRef.current?.releaseAll();
    setPlaying(false);
    onPlaybackStateChange?.(false);
  };

  const moveTo = (index) => {
    const next = Math.max(0, Math.min(trace.length - 1, index));
    setCursor(next);
    onBeatChangeRef.current?.(next);
    if (playingRef.current) {
      if (timerRef.current) window.clearTimeout(timerRef.current);
      playBeat(next);
    }
  };

  const beatDurationMs = 60000 / Math.max(1, Number(bpm) || 92);
  const elapsed = cursor * beatDurationMs / 1000 / speed;
  const duration = trace.length * beatDurationMs / 1000 / speed;
  const togglePlayback = () => {
    if (playingRef.current) {
      if (noteEvents.length) pause();
      else pauseGeneric();
    } else if (noteEvents.length) {
      void startNotePlayback(false);
    } else {
      void start();
    }
  };
  const seekTo = (seconds) => {
    const target = Math.max(0, Math.min(
      noteEvents.length ? Number(totalDurationSec) : duration,
      Number(seconds) || 0,
    ));
    if (noteEvents.length) {
      const wasPlaying = playingRef.current;
      if (wasPlaying) pause();
      playbackSecRef.current = target;
      pausedAtRef.current = target;
      playbackPausedRef.current = true;
      setPlaybackSec(target);
      onPlaybackTime?.(target);
      const activeEvent = noteEventsRef.current.find((event) => (
        Number(event.start_sec) <= target
        && Number(event.start_sec) + Number(event.duration_sec) > target
      ));
      // Unflagged notes carry no step (null); Number(null) would select beat 0.
      if (activeEvent && Number.isInteger(activeEvent.step)) {
        onBeatChangeRef.current?.(activeEvent.step);
      }
      return;
    }
    moveTo(Math.floor(target / Math.max(beatDurationMs / 1000, 0.001)));
  };
  const seekAndPlay = (seconds, version = audioVersionRef.current) => {
    const target = Math.max(0, Math.min(
      noteEventsRef.current.length ? Number(totalDurationSec) : duration,
      Number(seconds) || 0,
    ));
    if (version) {
      audioVersionRef.current = version;
      onAudioVersionChangeRef.current?.(version);
    }
    if (!noteEventsRef.current.length) {
      seekTo(target);
      if (!playingRef.current) void start();
      return;
    }
    void startNotePlayback(false, target, version);
  };
  const switchAudioVersion = (version) => {
    audioVersionRef.current = version;
    if (playingRef.current && noteEventsRef.current.length) {
      seekAndPlay(playbackSecRef.current, version);
    } else {
      onAudioVersionChangeRef.current?.(version);
    }
  };
  const restartPlayback = () => {
    if (noteEvents.length) {
      stop();
      playbackPausedRef.current = false;
      pausedAtRef.current = 0;
      playbackSecRef.current = 0;
      setPlaybackSec(0);
      window.setTimeout(() => void startNotePlayback(false), 0);
      return;
    }
    stop();
    setCursor(0);
    window.setTimeout(() => void start(), 0);
  };

  useImperativeHandle(ref, () => ({
    toggle: togglePlayback,
    play: () => (noteEvents.length ? startNotePlayback(false) : start()),
    pause: () => (noteEvents.length ? pause() : pauseGeneric()),
    restart: restartPlayback,
    seekTo,
    seekAndPlay,
    loopIssue: toggleLoopIssue,
    magnify: startMagnifyPlayback,
  }), [
    noteEvents.length,
    pause,
    pauseGeneric,
    restartPlayback,
    seekAndPlay,
    seekTo,
    start,
    startMagnifyPlayback,
    startNotePlayback,
    toggleLoopIssue,
    togglePlayback,
  ]);

  if (studio) {
    const canLoopIssue = Boolean(
      noteEvents.some((event) => event.is_flagged)
      && issueWindow
      && issueWindow[1] > issueWindow[0],
    );
    return (
      <section className="studio-transport">
        <div className="studio-transport-primary">
          <button className="studio-transport-play" onClick={togglePlayback} type="button">
            {loadingSamples ? "Loading..." : playing ? "Pause" : playbackPausedRef.current ? "Resume" : "Play"}
          </button>
          <button aria-label="Restart" className="studio-transport-icon" onClick={restartPlayback} type="button">
            <SkipBack aria-hidden="true" size={16} />
          </button>
          <span className="studio-transport-time">
            {formatTime(noteEvents.length ? playbackSec : elapsed)} / {formatTime(noteEvents.length ? totalDurationSec : duration)}
          </span>
        </div>
        <input
          aria-label="Seek playback"
          className="studio-seek"
          max={noteEvents.length ? Math.max(totalDurationSec, 0.01) : Math.max(duration, 0.01)}
          min="0"
          onChange={(event) => seekTo(Number(event.target.value))}
          step="0.05"
          type="range"
          value={Math.min(noteEvents.length ? playbackSec : elapsed, noteEvents.length ? totalDurationSec : duration)}
        />
        {noteEvents.length > 0 && (
          <>
            <div aria-label="Playback instrument" className="studio-segmented" role="group">
              {PLAYBACK_INSTRUMENTS.map(([value, label]) => (
                <button aria-pressed={instrument === value} className={instrument === value ? "active" : ""} key={value} onClick={() => setInstrument(value)} type="button">
                  {label}
                </button>
              ))}
            </div>
            <div aria-label="Playback version" className="studio-segmented" role="group">
              {[
                ["original", "Original", "original"],
                ["fixed", "Fixed", "fixed"],
              ].map(([value, label, color]) => (
                <button aria-pressed={audioVersion === value} className={audioVersion === value ? "active" : ""} key={value} onClick={() => switchAudioVersion(value)} type="button">
                  <i className={`studio-version-dot ${color}`} />{label}
                </button>
              ))}
            </div>
            <div className="studio-defect-audition">
              <button aria-pressed={loop} className={loop ? "active" : ""} disabled={!canLoopIssue} onClick={toggleLoopIssue} title={canLoopIssue ? "Loop the selected defect" : "No flagged beats"} type="button">Loop Issue</button>
              <button disabled={!canLoopIssue} onClick={startMagnifyPlayback} title={canLoopIssue ? "Audition original then repaired" : "No flagged beats"} type="button">Magnify Defect</button>
            </div>
            {magnifyPhase && <span className="magnify-phase-badge" role="status">{magnifyPhase === "original" ? "Defect (Original)…" : "Repaired (Fixed)…"}</span>}
          </>
        )}
        {playbackNotice && <p className="transport-caption" role="status">{playbackNotice}</p>}
      </section>
    );
  }

  return (
    <section className={`panel transport ${compact ? "transport-compact" : ""}`}>
      {onAudioVersionChange && (
        <div aria-label="Audio version" className="uploaded-audio-version" role="group">
          <button
            aria-pressed={audioVersion === "original"}
            className={audioVersion === "original" ? "active" : ""}
            onClick={() => onAudioVersionChange("original")}
            type="button"
          >
            Original
          </button>
          <button
            aria-pressed={audioVersion === "fixed"}
            className={audioVersion === "fixed" ? "active" : ""}
            onClick={() => onAudioVersionChange("fixed")}
            type="button"
          >
            CASCADe Fixed
          </button>
        </div>
      )}
      <div className="transport-line">
        <div className="transport-controls">
          <button aria-label="Previous beat" className="icon-button" disabled={!trace.length} onClick={() => moveTo(cursor - 1)} type="button">|‹</button>
          {playing ? (
            <button aria-label="Pause audio" className="icon-button active" onClick={stop} type="button">Ⅱ</button>
          ) : (
            <button aria-label="Play audio" className="icon-button active" disabled={!trace.length} onClick={start} type="button">▶</button>
          )}
          <button aria-label="Next beat" className="icon-button" disabled={!trace.length} onClick={() => moveTo(cursor + 1)} type="button">›|</button>
          <button
            aria-label={loopWindow ? "Toggle four-beat loop" : "Toggle loop"}
            className={`icon-button ${loop ? "active" : ""}`}
            onClick={() => setLoop((value) => {
              const next = !value;
              loopAnchorRef.current = next && loopWindowRef.current
                ? loopWindowRef.current[0]
                : null;
              return next;
            })}
            title={loopWindow ? `Four-beat loop ${loop ? "on" : "off"}` : "Toggle loop"}
            type="button"
          >
            ↻
          </button>
        </div>
        <div className="transport-center">
          <div aria-label="AI uncertainty by beat" className="energy-bars">
            {trace.slice(0, 60).map((beat, index) => (
              <span
                className={`energy-bar ${index <= cursor ? "lit" : ""}`}
                key={index}
                style={{ height: `${3 + Number(beat.uncertainty || 0) * 15}px` }}
              />
            ))}
          </div>
          <div className="transport-progress">
            <span className="transport-time">{formatTime(elapsed)}</span>
            <input
              aria-label="Move through audio"
              max={Math.max(trace.length - 1, 0)}
              min="0"
              onChange={(event) => moveTo(Number(event.target.value))}
              type="range"
              value={Math.min(cursor, Math.max(trace.length - 1, 0))}
            />
            <span className="transport-time">{formatTime(duration)}</span>
          </div>
        </div>
        <div className="transport-extra">
          <label aria-label="Volume" className="volume-control">
            <span aria-hidden="true">◖</span>
            <input
              aria-label="Volume"
              max="0"
              min="-28"
              onChange={(event) => setVolume(Number(event.target.value))}
              type="range"
              value={volume}
            />
          </label>
          <button
            aria-label={`Playback speed ${speed}x`}
            className="speed-button"
            onClick={() => setSpeed((value) => (value === 1 ? 0.75 : 1))}
            type="button"
          >
            {speed}x
          </button>
        </div>
      </div>
      {compact && <span className="transport-caption">{loopWindow && loop ? "Four-beat comparison loop" : "Score playback"} · {Number(bpm) || 92} BPM</span>}
    </section>
  );
});

export default AudioTransport;
