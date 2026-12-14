import type { EpistemicTag } from '../cartridges/schema';

export function EpistemicBadge({ tag }: { tag: EpistemicTag }) {
  const cls =
    tag === 'LIVE_OBSERVED'
      ? 'adam-badge adam-badge-live'
      : tag === 'STRESS_SIM_TAIL'
        ? 'adam-badge adam-badge-sim'
        : 'adam-badge adam-badge-feed';
  const label =
    tag === 'LIVE_OBSERVED' ? 'LIVE' : tag === 'STRESS_SIM_TAIL' ? 'SIM TAIL' : tag;
  return <span className={cls}>{label}</span>;
}
