import * as Tone from "tone";

const SAMPLE_FILES = {
  piano: {
    C2: "C2.mp3", "D#2": "Ds2.mp3", "F#2": "Fs2.mp3", A2: "A2.mp3",
    C3: "C3.mp3", "D#3": "Ds3.mp3", "F#3": "Fs3.mp3", A3: "A3.mp3",
    C4: "C4.mp3", "D#4": "Ds4.mp3", "F#4": "Fs4.mp3", A4: "A4.mp3",
    C5: "C5.mp3", "D#5": "Ds5.mp3", "F#5": "Fs5.mp3", A5: "A5.mp3",
    C6: "C6.mp3",
  },
  guitar: {
    E2: "E2.mp3", G2: "G2.mp3", "A#2": "Bb2.mp3", "C#3": "Db3.mp3",
    E3: "E3.mp3", G3: "G3.mp3", "A#3": "Bb3.mp3", "C#4": "Db4.mp3",
    E4: "E4.mp3", G4: "G4.mp3", "A#4": "Bb4.mp3", "C#5": "Db5.mp3",
    E5: "E5.mp3",
  },
  violin: {
    A3: "A3.mp3", C4: "C4.mp3", E4: "E4.mp3", G4: "G4.mp3",
    A4: "A4.mp3", C5: "C5.mp3", E5: "E5.mp3", G5: "G5.mp3",
    A5: "A5.mp3", C6: "C6.mp3", E6: "E6.mp3", G6: "G6.mp3",
    A6: "A6.mp3", C7: "C7.mp3",
  },
  "double-bass": {
    "F#1": "Fs1.mp3", G1: "G1.mp3", "A#1": "As1.mp3", C2: "C2.mp3",
    D2: "D2.mp3", E2: "E2.mp3", "F#2": "Fs2.mp3", "G#2": "Gs2.mp3",
    A2: "A2.mp3", "C#3": "Cs3.mp3", E3: "E3.mp3", "G#3": "Gs3.mp3",
    B3: "B3.mp3",
  },
};

export const PLAYBACK_INSTRUMENTS = [
  ["piano", "Piano"],
  ["guitar", "Guitar"],
  ["violin", "Violin"],
  ["double-bass", "Double Bass"],
];
const SUPPORTED_INSTRUMENTS = new Set(Object.keys(SAMPLE_FILES));
const RELEASE_SEC = { piano: 1.2, guitar: 0.9, violin: 0.5, "double-bass": 0.6 };

const instrumentPromises = new Map();
const instrumentNodes = new Map();
let lastScheduledInspection = Object.freeze([]);

if (typeof window !== "undefined") {
  const inspectionDescriptor = Object.getOwnPropertyDescriptor(
    window,
    "__cascadeLastScheduled",
  );
  if (!inspectionDescriptor || inspectionDescriptor.configurable) {
    Object.defineProperty(window, "__cascadeLastScheduled", {
      configurable: true,
      enumerable: false,
      get: () => lastScheduledInspection,
    });
  }
}

function publishScheduledInspection(events) {
  lastScheduledInspection = Object.freeze(
    events.map((event) => Object.freeze(event)),
  );
}

function connectToOutput(instrument) {
  const reverb = new Tone.Reverb({ decay: 1.6, wet: 0.14 });
  const limiter = new Tone.Limiter(-2);
  instrument.chain(reverb, limiter, Tone.Destination);
  return { instrument, reverb, limiter };
}

function createFallbackInstrument(instrumentName) {
  const fallback = new Tone.PolySynth(Tone.Synth, {
    maxPolyphony: 48,
    oscillator: {
      type: { guitar: "sine", violin: "sawtooth", "double-bass": "sawtooth" }[instrumentName] || "triangle",
    },
    envelope: { attack: 0.025, decay: 0.28, sustain: 0.24, release: 0.65 },
  });
  fallback.volume.value = -10;
  return connectToOutput(fallback);
}

function loadSampledInstrument(instrumentName) {
  if (instrumentNodes.has(instrumentName)) {
    return Promise.resolve(instrumentNodes.get(instrumentName));
  }
  if (instrumentPromises.has(instrumentName)) {
    return instrumentPromises.get(instrumentName);
  }
  const promise = new Promise((resolve) => {
    let sampler;
    let settled = false;
    let timeoutId;
    const finishWithFallback = (error) => {
      if (settled) return;
      settled = true;
      window.clearTimeout(timeoutId);
      console.error(`Could not load local ${instrumentName} samples; using synth fallback.`, error);
      sampler?.dispose();
      const routed = createFallbackInstrument(instrumentName);
      instrumentNodes.set(instrumentName, { ...routed, fallback: true, error });
      resolve(instrumentNodes.get(instrumentName));
    };
    timeoutId = window.setTimeout(
      () => finishWithFallback(new Error("Instrument samples did not finish loading.")),
      20000,
    );
    sampler = new Tone.Sampler({
      urls: SAMPLE_FILES[instrumentName],
      baseUrl: `${import.meta.env.BASE_URL}samples/${instrumentName}/`,
      attack: 0.01,
      release: RELEASE_SEC[instrumentName] ?? 0.9,
      maxPolyphony: 48,
      onload: () => {
        if (settled) return;
        settled = true;
        window.clearTimeout(timeoutId);
        sampler.volume.value = -6;
        const routed = connectToOutput(sampler);
        instrumentNodes.set(instrumentName, { ...routed, fallback: false });
        resolve(instrumentNodes.get(instrumentName));
      },
      onerror: (error) => finishWithFallback(
        error instanceof Error ? error : new Error(String(error || "Sample loading failed.")),
      ),
    });
  });
  instrumentPromises.set(instrumentName, promise);
  return promise;
}

export function ensureSamplerReady(instrumentName = "piano") {
  if (!SUPPORTED_INSTRUMENTS.has(instrumentName)) {
    return Promise.reject(new Error(`Unsupported playback instrument: ${instrumentName}`));
  }
  return loadSampledInstrument(instrumentName);
}

export async function playNoteEvents(
  noteEvents,
  {
    instrument = "piano",
    version = "fixed",
    startSec = 0,
    endSec,
    loop = false,
    onTimeUpdate,
    onStop,
    onFallback,
    onLoading,
    mutedVoices = new Set(),
    soloVoices = new Set(),
  } = {},
) {
  if (!SUPPORTED_INSTRUMENTS.has(instrument)) {
    throw new Error(`Unsupported playback instrument: ${instrument}`);
  }
  const events = Array.isArray(noteEvents) ? noteEvents : [];
  const sourceEndSec = events.reduce(
    (end, event) => Math.max(
      end,
      Number(event.start_sec) + Number(event.duration_sec),
    ),
    0,
  );
  const rangeStart = Math.max(0, Number(startSec) || 0);
  const rangeEnd = Math.min(
    sourceEndSec,
    endSec == null ? sourceEndSec : Number(endSec),
  );
  const rangeDuration = rangeEnd - rangeStart;
  if (!events.length || !Number.isFinite(rangeDuration) || rangeDuration <= 0) {
    throw new Error("No note events are available in the selected playback range.");
  }
  const scheduledInspection = [];
  publishScheduledInspection(scheduledInspection);

  onLoading?.(true);
  let routed;
  try {
    await Tone.start();
    routed = await ensureSamplerReady(instrument);
  } finally {
    onLoading?.(false);
  }
  if (routed.fallback) onFallback?.(routed.error);

  Tone.Transport.stop();
  Tone.Transport.cancel(0);
  Tone.Transport.position = 0;
  Tone.Transport.loop = loop;
  Tone.Transport.loopStart = 0;
  Tone.Transport.loopEnd = rangeDuration;
  for (const event of events) {
    const voice = String(event.voice || "");
    if (soloVoices.size > 0) {
      if (!soloVoices.has(voice)) continue;
    } else if (mutedVoices.has(voice)) {
      continue;
    }
    const eventStart = Number(event.start_sec);
    const eventEnd = eventStart + Number(event.duration_sec);
    const clippedStart = Math.max(eventStart, rangeStart);
    const clippedEnd = Math.min(eventEnd, rangeEnd);
    if (
      !Number.isFinite(eventStart)
      || !Number.isFinite(eventEnd)
      || clippedEnd <= clippedStart
    ) continue;
    const isOriginal = version === "original";
    const hasFix = event.suggested_midi != null
      && Number(event.suggested_midi) !== Number(event.midi);
    const useFixedPitch = !isOriginal && hasFix && event.accepted !== false;
    const midiToPlay = useFixedPitch
      ? Number(event.suggested_midi)
      : Number(isOriginal ? event.midi : (event.active_midi ?? event.midi));
    if (!Number.isFinite(midiToPlay)) continue;
    const noteName = Tone.Frequency(midiToPlay, "midi").toNote();
    const duration = clippedEnd - clippedStart;
    const velocity = Math.max(
      0.05,
      Math.min(1, (Number(event.velocity) || 64) / 127),
    );
    if (event.is_flagged) {
      scheduledInspection.push({
        id: event.id,
        step: event.step,
        startSec: clippedStart,
        version,
        originalMidi: Number(event.midi),
        playedMidi: midiToPlay,
        playedNote: noteName,
      });
    }
    Tone.Transport.schedule(
      (time) => routed.instrument.triggerAttackRelease(
        noteName,
        duration,
        time,
        velocity,
      ),
      clippedStart - rangeStart,
    );
  }
  publishScheduledInspection(scheduledInspection);

  let stopped = false;
  let paused = false;
  let timerId = null;
  const stop = () => {
    if (stopped) return;
    stopped = true;
    if (timerId !== null) window.clearInterval(timerId);
    Tone.Transport.stop();
    Tone.Transport.cancel(0);
    routed.instrument.releaseAll?.();
    onStop?.();
  };
  if (!loop) Tone.Transport.scheduleOnce(stop, rangeDuration + 0.35);
  onTimeUpdate?.(rangeStart);
  const startTimer = () => {
    if (timerId !== null) window.clearInterval(timerId);
    timerId = window.setInterval(() => {
      const elapsed = Tone.Transport.seconds;
      const sourceTime = loop
        ? rangeStart + (elapsed % rangeDuration)
        : Math.min(rangeEnd, rangeStart + elapsed);
      onTimeUpdate?.(sourceTime);
    }, 80);
  };
  startTimer();
  Tone.Transport.start("+0.05");

  return {
    stop,
    pause: () => {
      paused = true;
      Tone.Transport.pause();
      routed.instrument.releaseAll?.();
      if (timerId !== null) window.clearInterval(timerId);
      timerId = null;
    },
    resume: () => {
      if (!paused) return;
      paused = false;
      Tone.Transport.start();
      startTimer();
    },
    seekTo: (seconds) => {
      Tone.Transport.stop();
      Tone.Transport.cancel(0);
      Tone.Transport.position = Math.max(0, Number(seconds) - rangeStart);
    },
    fallback: routed.fallback,
  };
}

export function playMagnifyDefect(
  noteEvents,
  {
    instrument = "piano",
    startSec = 0,
    endSec,
    focusStep,
    onPhaseChange,
    onTimeUpdate,
    onStop,
    onLoading,
    onFallback,
  } = {},
) {
  const events = (Array.isArray(noteEvents) ? noteEvents : []).map((event) => {
    const isSpotlight = event.is_flagged
      && (focusStep == null || Number(event.step) === Number(focusStep));
    const baseVelocity = (Number(event.velocity) || 64) / 127;
    const scaledVelocity = Math.min(1, baseVelocity * (isSpotlight ? 1.25 : 0.65));
    return { ...event, velocity: Math.round(scaledVelocity * 127) };
  });
  let cancelled = false;
  let settled = false;
  let delayTimer = null;
  let currentController = null;
  let resolveFinished;
  let rejectFinished;
  const finished = new Promise((resolve, reject) => {
    resolveFinished = resolve;
    rejectFinished = reject;
  });

  const finish = () => {
    if (settled) return;
    settled = true;
    onStop?.();
    resolveFinished();
  };
  const fail = (error) => {
    if (settled) return;
    cancelled = true;
    settled = true;
    if (delayTimer !== null) window.clearTimeout(delayTimer);
    currentController?.stop();
    currentController = null;
    onStop?.();
    rejectFinished(error);
  };
  const stop = () => {
    if (cancelled || settled) return;
    cancelled = true;
    if (delayTimer !== null) {
      window.clearTimeout(delayTimer);
      delayTimer = null;
    }
    currentController?.stop();
    currentController = null;
    finish();
  };

  const playPhase = async (version) => {
    if (cancelled) return;
    onPhaseChange?.(version);
    let finishPhase;
    const phaseFinished = new Promise((resolve) => {
      finishPhase = resolve;
    });
    try {
      const controller = await playNoteEvents(events, {
        instrument,
        version,
        startSec,
        endSec,
        loop: false,
        onTimeUpdate,
        onLoading,
        onFallback,
        onStop: finishPhase,
      });
      if (cancelled) {
        controller.stop();
        finishPhase();
        return;
      }
      currentController = controller;
      await phaseFinished;
      if (currentController === controller) currentController = null;
      if (cancelled) return;
      if (version === "original") {
        delayTimer = window.setTimeout(() => {
          delayTimer = null;
          void playPhase("fixed");
        }, 400);
      } else {
        finish();
      }
    } catch (error) {
      fail(error);
    }
  };

  void playPhase("original");
  return { stop, finished };
}

export function createSatbPlayer({ onBeatChange, onPlayingChange, onError } = {}) {
  let synth = null;
  let timer = null;
  let trace = [];
  let cursor = 0;
  let bpm = 92;
  let playing = false;

  const notifyBeat = (index) => onBeatChange?.(index);

  const stopTimer = () => {
    if (timer !== null) {
      window.clearTimeout(timer);
      timer = null;
    }
  };

  const stop = () => {
    playing = false;
    stopTimer();
    synth?.releaseAll();
    onPlayingChange?.(false);
  };

  const playBeat = (index) => {
    if (!playing || trace.length === 0) return;
    if (index >= trace.length) {
      stop();
      cursor = 0;
      notifyBeat(cursor);
      return;
    }
    cursor = Math.max(0, index);
    const notes = Object.values(trace[cursor]?.chord || {})
      .map((midi) => Number(midi))
      .filter(Number.isFinite)
      .map((midi) => Tone.Frequency(midi, "midi").toNote());
    if (notes.length) synth?.triggerAttackRelease(notes, "8n", undefined, 0.72);
    notifyBeat(cursor);
    timer = window.setTimeout(() => playBeat(cursor + 1), 60000 / bpm);
  };

  return {
    async start() {
      if (!trace.length || playing) return;
      try {
        await Tone.start();
        if (!synth) {
          synth = new Tone.PolySynth(Tone.Synth, {
            oscillator: { type: "triangle" },
            envelope: { attack: 0.025, decay: 0.22, sustain: 0.3, release: 0.5 },
          }).toDestination();
          synth.volume.value = -12;
        }
        playing = true;
        onPlayingChange?.(true);
        playBeat(Math.min(cursor, trace.length - 1));
      } catch (error) {
        onError?.(error);
        throw error;
      }
    },
    pause: stop,
    setTrace(nextTrace) {
      trace = Array.isArray(nextTrace) ? nextTrace : [];
      if (cursor >= trace.length) {
        cursor = Math.max(0, trace.length - 1);
        notifyBeat(cursor);
      }
    },
    setBpm(nextBpm) {
      const value = Number(nextBpm);
      if (Number.isFinite(value)) bpm = Math.max(60, Math.min(140, value));
    },
    seek(index) {
      if (!trace.length) return;
      cursor = Math.max(0, Math.min(trace.length - 1, Number(index) || 0));
      notifyBeat(cursor);
      if (playing) {
        stopTimer();
        playBeat(cursor);
      }
    },
    getCursor() {
      return cursor;
    },
    getPlaying() {
      return playing;
    },
    dispose() {
      stop();
      synth?.dispose();
      synth = null;
    },
  };
}
