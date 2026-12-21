import type { Segment } from '@/types/Transcript';

// Segment arrays are replaced when a transcript changes. Cache interval
// indexes so playback never scans the entire song on every animation frame.
const timelines = new WeakMap<
  readonly Segment[],
  { ends: number[]; longestIndices: number[]; overlaps: Set<number> }
>();

function timeline(segments: readonly Segment[]) {
  const cached = timelines.get(segments);
  if (cached) return cached;
  const ends: number[] = [];
  const longestIndices: number[] = [];
  const overlaps = new Set<number>();
  let longest = -1;
  for (let i = 0; i < segments.length; i++) {
    const segment = segments[i];
    if (longest >= 0 && segments[longest].end > segment.start) {
      overlaps.add(longest);
      overlaps.add(i);
    }
    if (longest < 0 || segment.end > segments[longest].end) longest = i;
    ends.push(segments[longest].end);
    longestIndices.push(longest);
  }
  const result = { ends, longestIndices, overlaps };
  timelines.set(segments, result);
  return result;
}

export const overlappingCueIndices = (segments: readonly Segment[]) => timeline(segments).overlaps;

export const previousCueEnd = (segments: readonly Segment[], index: number) =>
  timeline(segments).ends[index - 1] ?? 0;

export const lastEndingCueBefore = (segments: readonly Segment[], index: number) =>
  timeline(segments).longestIndices[index - 1] ?? -1;

export function firstCueAfter(segments: readonly Segment[], time: number): number {
  let left = 0;
  let right = segments.length;
  while (left < right) {
    const middle = (left + right) >>> 1;
    if (segments[middle].start <= time) left = middle + 1;
    else right = middle;
  }
  return left;
}

/** Active members of an overlapping timeline, in chronological display order. */
export function activeOverlappingCues(
  segments: readonly Segment[],
  time: number,
  lead: number,
): number[] {
  const { ends, overlaps } = timeline(segments);
  if (!overlaps.size) return [];
  const active: number[] = [];
  const limit = firstCueAfter(segments, time + lead);
  for (let i = limit - 1; i >= 0 && ends[i] > time; i--) {
    const cue = segments[i];
    if (overlaps.has(i) && cue.end > time) active.push(i);
  }
  // A lead-in must not turn two adjacent groups into concurrent subtitles.
  const startedEnd = active.reduce(
    (end, i) => (segments[i].start <= time ? Math.max(end, segments[i].end) : end),
    -Infinity,
  );
  if (startedEnd > time) {
    return active.filter((i) => segments[i].start < startedEnd).reverse();
  }
  const first = active.at(-1);
  return first === undefined
    ? []
    : active.filter((i) => segments[i].start === segments[first].start).reverse();
}

// Small timing leads keep lyric transitions visually in sync with the audio.
export const LYRICS_LEAD = 0.15;
export const WORD_HIGHLIGHT_LEAD = 0.25;
export const SEGMENT_LINGER = 0.5;
export const GAP_THRESHOLD_SEC = 3.5;
export const BUBBLE_COUNTDOWN_SEC = 3.0;

/** Finds the displayed segment, using `hint` to skip already-passed entries. */
export function findCurrentSegment(segments: Segment[], time: number, hint: number): number {
  const overlapping = activeOverlappingCues(segments, time, LYRICS_LEAD);
  if (overlapping.length) return overlapping[overlapping.length - 1];
  if (overlappingCueIndices(segments).size) {
    const next = firstCueAfter(segments, time + LYRICS_LEAD);
    const previous = lastEndingCueBefore(segments, next);
    if (previous < 0) return 0;
    const end = segments[previous].end;
    if (
      next === segments.length ||
      time < end + SEGMENT_LINGER ||
      segments[next].start - end < GAP_THRESHOLD_SEC
    ) {
      return previous;
    }
    return next;
  }
  const start = hint < segments.length && time >= segments[hint].start - LYRICS_LEAD ? hint : 0;

  for (let i = start; i < segments.length; i++) {
    if (time >= segments[i].end + SEGMENT_LINGER) {
      const next = i + 1;

      // Keep a finished line through short pauses until the next line's lead-in.
      if (
        next < segments.length &&
        segments[next].start - segments[i].end < GAP_THRESHOLD_SEC &&
        time < segments[next].start - LYRICS_LEAD
      ) {
        return i;
      }

      continue;
    }

    const next = i + 1;
    if (next < segments.length && time >= segments[next].start - LYRICS_LEAD) {
      return next;
    }

    return i;
  }

  return Math.max(0, segments.length - 1);
}

export function selectPlaybackCues(segments: Segment[], time: number, hint: number) {
  const overlapping = activeOverlappingCues(segments, time, LYRICS_LEAD);
  const index = overlapping.at(-1) ?? findCurrentSegment(segments, time, hint);
  const indices = overlapping.length ? overlapping : [index];
  const nextIndex = overlappingCueIndices(segments).size
    ? Math.max(index + 1, firstCueAfter(segments, time + LYRICS_LEAD))
    : index + 1;
  return { index, indices, nextIndex };
}
