/** The attempt wall clock is authoritative; inclusive stages may overlap. */
export function analysisIntervals<T extends { at_seconds: number; data: Record<string, unknown> }>(
  events: T[],
  totalSeconds: number,
) {
  const total = Math.max(0.001, Number.isFinite(totalSeconds) ? totalSeconds : 0);
  const intervals = events
    .flatMap((event) => {
      const duration = event.data?.seconds;
      if (
        typeof duration !== 'number' ||
        !Number.isFinite(duration) ||
        duration <= 0 ||
        !Number.isFinite(event.at_seconds)
      )
        return [];
      const end = Math.min(total, Math.max(0, event.at_seconds));
      const start = Math.min(total, Math.max(0, event.at_seconds - duration));
      if (end <= start) return [];
      const kind =
        event.data.timing_kind === 'wait'
          ? 'wait'
          : event.data.background === true
            ? 'background'
            : 'work';
      return [{ event, duration, start, end, kind }];
    })
    .sort((a, b) => a.start - b.start);
  return { total, intervals };
}
