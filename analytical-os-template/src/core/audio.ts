/* Optional tactile audio feedback via Web Audio API. Silent unless user enables audio. */
let ctx: AudioContext | null = null;

function prefersReducedMotion(): boolean {
  return typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
}

export function playCue(kind: 'click' | 'confirm' | 'alert', enabled: boolean): void {
  if (!enabled || prefersReducedMotion() || typeof window === 'undefined') return;
  try {
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;
    if (!ctx) ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    const freqs = { click: 520, confirm: 740, alert: 260 };
    osc.type = kind === 'alert' ? 'sawtooth' : 'sine';
    osc.frequency.value = freqs[kind];
    gain.gain.setValueAtTime(0.04, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 0.08);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.09);
  } catch {
    /* ignore audio errors */
  }
}
