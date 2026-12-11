// A tiny external clock so the playhead can move at display refresh rate
// without routing every frame through React state.
let anchorSec = 0;
let anchorStamp = 0;
let playing = false;
const MAX_EXTRAPOLATION_SEC = 0.25;

export function setPlayhead(seconds, isPlaying = playing) {
  anchorSec = Number(seconds) || 0;
  anchorStamp = performance.now();
  playing = Boolean(isPlaying);
}

export function setPlayheadPlaying(isPlaying) {
  anchorStamp = performance.now();
  playing = Boolean(isPlaying);
}

export function currentPlayheadSec() {
  if (!playing) return anchorSec;
  const elapsed = (performance.now() - anchorStamp) / 1000;
  return anchorSec + Math.min(elapsed, MAX_EXTRAPOLATION_SEC);
}
