import { memo, useLayoutEffect, useRef, useState } from 'react';

import { clampPlaybackScale } from '@/features/playback/lib/display-scale';
import {
  usePlaybackTransportActions,
  usePlaybackTransportState,
} from '@/features/playback/providers';
import {
  BUBBLE_COUNTDOWN_SEC,
  GAP_THRESHOLD_SEC,
  LYRICS_LEAD,
  SEGMENT_LINGER,
  WORD_HIGHLIGHT_LEAD,
} from '@/features/playback/utils/lyrics-gap';
import { romanizationEnabled } from '@/features/playback/utils/romanization';
import { cn } from '@/shared/utils/cn';
import type { AppConfig } from '@/types/AppConfig';
import type { Segment, Word } from '@/types/Transcript';

import { selectPlaybackCues, previousCueEnd } from '../utils/cue-timeline';

type WordStyle = {
  rgb: string;
  opacity: number;
};

const STYLES = {
  unsung: { rgb: 'rgb(255,255,255)', opacity: 0.5 },
  unsungEstimated: { rgb: 'rgb(255,200,100)', opacity: 0.4 },
  sung: { rgb: 'rgb(255,255,255)', opacity: 1.0 },
  nextLine: { rgb: 'rgb(255,255,255)', opacity: 0.35 },
  nextLineEstimated: { rgb: 'rgb(255,200,100)', opacity: 0.25 },
} as const;

const unsungStyle = (word: Word): WordStyle =>
  word.estimated === true ? STYLES.unsungEstimated : STYLES.unsung;

const nextLineStyle = (word: Word): WordStyle =>
  word.estimated === true ? STYLES.nextLineEstimated : STYLES.nextLine;

function lerp(a: number, b: number, t: number) {
  return a + (b - a) * t;
}

function interpolateStyle(from: WordStyle, to: WordStyle, t: number): WordStyle {
  const p = Math.max(0, Math.min(1, t));
  if (from.rgb === to.rgb) {
    return { rgb: to.rgb, opacity: lerp(from.opacity, to.opacity, p) };
  }
  const fm = from.rgb.match(/\d+/g);
  const tm = to.rgb.match(/\d+/g);
  if (fm === null || tm === null) {
    return to;
  }
  const r = Math.round(lerp(+fm[0], +tm[0], p));
  const g = Math.round(lerp(+fm[1], +tm[1], p));
  const b = Math.round(lerp(+fm[2], +tm[2], p));
  return {
    rgb: `rgb(${r},${g},${b})`,
    opacity: lerp(from.opacity, to.opacity, p),
  };
}

// --- Per-frame DOM updates (called via rAF subscriber, no React re-renders) ---

function computeWordStyle(word: Word, time: number, isActive: boolean): WordStyle {
  const base = unsungStyle(word);
  if (!isActive) {
    return base;
  }

  const wStart = word.start - WORD_HIGHLIGHT_LEAD;
  const wEnd = word.end - WORD_HIGHLIGHT_LEAD;

  if (time >= wEnd) {
    return STYLES.sung;
  }
  if (time >= wStart) {
    return interpolateStyle(base, STYLES.sung, (time - wStart) / (wEnd - wStart));
  }
  return base;
}

function updateWordSpans(
  spans: (HTMLSpanElement | null)[],
  words: Word[],
  time: number,
  isActive: boolean,
) {
  for (let i = 0; i < words.length; i++) {
    const span = spans[i];
    if (!span) {
      continue;
    }
    const s = computeWordStyle(words[i], time, isActive);
    span.style.color = s.rgb;
    span.style.opacity = String(s.opacity);
  }
}

function updateCountdown(el: HTMLSpanElement | null, showCountdown: boolean, timeUntil: number) {
  if (!el) {
    return;
  }

  if (showCountdown) {
    el.style.display = '';
    el.textContent = String(Math.ceil(timeUntil));
  } else {
    el.style.display = 'none';
  }
}

// --- Word rendering ---

type WordTokenProps = {
  word: Word;
  hasReading: boolean;
  reading?: string;
  isLast: boolean;
  readingClass: string;
  refSetter?: (el: HTMLSpanElement | null) => void;
  style: WordStyle;
};

function WordToken({
  word,
  hasReading,
  reading,
  isLast,
  readingClass,
  refSetter,
  style,
}: WordTokenProps) {
  return (
    <span
      ref={refSetter}
      className={hasReading ? 'inline-flex flex-col items-center leading-tight' : undefined}
      style={{ color: style.rgb, opacity: style.opacity }}
    >
      {hasReading && (
        <span className={`block leading-tight font-medium opacity-80 ${readingClass}`}>
          {reading ?? '\u00A0'}
        </span>
      )}
      <span>{word.word}</span>
      {!hasReading && !isLast ? ' ' : ''}
    </span>
  );
}

type LyricsVerticalPosition = NonNullable<AppConfig['lyrics_vertical_position']>;

type LyricsHorizontalPosition = NonNullable<AppConfig['lyrics_horizontal_position']>;

const verticalClass: Record<LyricsVerticalPosition, string> = {
  bottom: 'top-[8rem] bottom-[calc(2rem+env(safe-area-inset-bottom))] justify-end sm:bottom-[60px]',
  center: 'inset-y-[6rem] justify-center',
  top: 'top-[calc(2rem+env(safe-area-inset-top))] bottom-[10rem] justify-start overflow-visible sm:top-[60px]',
};

const horizontalItemsClass: Record<LyricsHorizontalPosition, string> = {
  left: 'items-start',
  center: 'items-center',
  right: 'items-end',
};

const horizontalTextClass: Record<LyricsHorizontalPosition, string> = {
  left: 'text-left justify-start',
  center: 'text-center justify-center',
  right: 'text-right justify-end',
};

const COUNTDOWN_CLASS =
  'absolute -top-12 left-2 z-10 flex size-10 items-center justify-center rounded-full bg-black/40 text-[1rem] font-bold text-white sm:-left-9 sm:-top-9';

const lineClass = (
  hasReading: boolean,
  base: string,
  gap: string,
  horizontalPosition: LyricsHorizontalPosition,
) =>
  hasReading
    ? `flex flex-wrap items-end ${horizontalTextClass[horizontalPosition]} ${gap} ${base}`
    : `text-balance ${horizontalTextClass[horizontalPosition]} ${base}`;

// --- Component ---

const hasReading = (word: Word): boolean => typeof word.reading === 'string' && word.reading !== '';

const wordKey = (word: Word): string => `${word.start}-${word.end}-${word.word}`;

type SegmentVisibility = {
  segment: Segment;
  isActive: boolean;
  bridgeShortGap: boolean;
  showCountdown: boolean;
  showCurrent: boolean;
  showNext: boolean;
  timeUntil: number;
};

const segmentEdges = (segments: readonly Segment[], index: number) => ({
  gapBefore:
    index === 0 ? segments[index].start : segments[index].start - previousCueEnd(segments, index),
});

function segmentVisibility(
  segments: readonly Segment[],
  index: number,
  time: number,
  nextIndex: number,
): SegmentVisibility {
  const segment = segments[index];
  const { gapBefore } = segmentEdges(segments, index);
  const nextStart = segments[nextIndex]?.start ?? Infinity;
  const timeUntil = segment.start - time;
  const isActive = time >= segment.start - LYRICS_LEAD && time <= segment.end + SEGMENT_LINGER;
  const showCountdown =
    gapBefore >= GAP_THRESHOLD_SEC && timeUntil > 0 && timeUntil <= BUBBLE_COUNTDOWN_SEC;
  const bridgeShortGap =
    time > segment.end + SEGMENT_LINGER && nextStart - segment.end < GAP_THRESHOLD_SEC;
  const showCurrent = isActive || showCountdown || bridgeShortGap;
  const nextIsContinuous =
    nextIndex < segments.length && nextStart - segment.end < GAP_THRESHOLD_SEC;
  const inLongGap = gapBefore >= GAP_THRESHOLD_SEC && timeUntil > LYRICS_LEAD;
  const showNext = [showCurrent, nextIsContinuous, !inLongGap || showCountdown].every(Boolean);

  return {
    segment,
    isActive,
    bridgeShortGap,
    showCountdown,
    showCurrent,
    showNext,
    timeUntil,
  };
}

type LyricsDisplayProps = {
  segments: Segment[];
  verticalPosition?: LyricsVerticalPosition | null;
  horizontalPosition?: LyricsHorizontalPosition | null;
  scale?: number | null;
  showRomanization: boolean;
  romanizationSettings?: AppConfig | null;
};

const lyricPositions = (props: LyricsDisplayProps) => ({
  vertical: props.verticalPosition ?? 'bottom',
  horizontal: props.horizontalPosition ?? 'center',
});

function selectionKey(value: ReturnType<typeof selectPlaybackCues>) {
  return `${value.index}:${value.indices.join(',')}:${value.nextIndex}`;
}

function LyricsDisplayImpl(props: LyricsDisplayProps) {
  const { segments, showRomanization } = props;
  const { vertical, horizontal } = lyricPositions(props);
  const scale = clampPlaybackScale(props.scale);
  const currentFontSize = `clamp(${1.35 * scale}rem, min(${7 * scale}svh, ${4 * scale}vw), ${2.5 * scale}rem)`;
  const nextFontSize = `clamp(${0.9 * scale}rem, min(${4.5 * scale}svh, ${2.8 * scale}vw), ${1.5 * scale}rem)`;
  const { isPlaying, paused } = usePlaybackTransportState();
  const { subscribe, getCurrentTime } = usePlaybackTransportActions();
  const animate = isPlaying && !paused;

  const [selection, setSelection] = useState(() =>
    selectPlaybackCues(segments, getCurrentTime(), 0),
  );
  const hintRef = useRef(selection.index);
  const renderedSelectionRef = useRef(selectionKey(selection));
  const pendingSelectionRef = useRef(renderedSelectionRef.current);
  const applyRef = useRef<((time: number) => void) | null>(null);
  const wordRefs = useRef(new Map<number, (HTMLSpanElement | null)[]>());
  const countdownRef = useRef<HTMLSpanElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const nextContainerRef = useRef<HTMLDivElement>(null);

  useLayoutEffect(() => {
    if (segments.length === 0) {
      return undefined;
    }

    let raf = 0;
    let cancelled = false;

    const apply = (time: number) => {
      const current = selectPlaybackCues(segments, time, hintRef.current);
      const idx = current.index;
      hintRef.current = idx;
      const key = selectionKey(current);
      if (key !== pendingSelectionRef.current) {
        pendingSelectionRef.current = key;
        setSelection(current);
      }
      // Wait for React to commit the selected cues before updating their DOM.
      if (key !== renderedSelectionRef.current) return;

      const visibility = segmentVisibility(segments, idx, time, current.nextIndex);

      if (containerRef.current) {
        containerRef.current.style.display = visibility.showCurrent ? '' : 'none';
      }
      if (nextContainerRef.current) {
        nextContainerRef.current.style.display = visibility.showNext ? '' : 'none';
      }

      updateCountdown(countdownRef.current, visibility.showCountdown, visibility.timeUntil);
      // Bridged finished lines are past every word's end, so treating them as
      // active keeps the already-sung colors instead of dropping to unsung.
      for (const index of current.indices) {
        const cue = segments[index];
        updateWordSpans(
          wordRefs.current.get(index) ?? [],
          cue.words,
          time,
          (time >= cue.start - LYRICS_LEAD && time <= cue.end + SEGMENT_LINGER) ||
            (index === idx && visibility.bridgeShortGap),
        );
      }
    };

    applyRef.current = apply;

    const cleanup = () => {
      cancelled = true;
      cancelAnimationFrame(raf);
      if (applyRef.current === apply) {
        applyRef.current = null;
      }
    };

    apply(getCurrentTime());

    let unsubscribe = () => {};
    if (animate) {
      const loop = () => {
        if (cancelled) {
          return;
        }
        apply(getCurrentTime());
        raf = requestAnimationFrame(loop);
      };
      raf = requestAnimationFrame(loop);
    } else {
      unsubscribe = subscribe((time) => apply(time));
    }

    return () => {
      cleanup();
      unsubscribe();
    };
  }, [segments, subscribe, getCurrentTime, animate]);

  // Synchronize visibility with the committed segment before paint.
  useLayoutEffect(() => {
    renderedSelectionRef.current = selectionKey(selection);
    applyRef.current?.(getCurrentTime());
  }, [selection, getCurrentTime]);

  if (segments.length === 0) {
    return null;
  }

  const nextSeg = segments[selection.nextIndex] ?? null;

  const visibleReading = (word: Word) =>
    showRomanization &&
    hasReading(word) &&
    (!word.language || romanizationEnabled(word.language, props.romanizationSettings))
      ? word.reading
      : undefined;
  const nextHasReading = nextSeg?.words.some((word) => visibleReading(word) !== undefined) ?? false;

  return (
    <div
      className={cn(
        'pointer-events-none absolute inset-x-0 z-10 flex flex-col gap-2 overflow-hidden px-3 sm:px-10',
        verticalClass[vertical],
        horizontalItemsClass[horizontal],
      )}
    >
      <div
        ref={containerRef}
        className="relative max-w-full rounded-lg bg-black/40 px-3 py-2 sm:px-5 sm:py-2.5"
        style={{ display: 'none' }}
      >
        <span ref={countdownRef} className={COUNTDOWN_CLASS} style={{ display: 'none' }} />
        {selection.indices.map((index) => {
          const seg = segments[index];
          if (!seg?.words.length) return null;
          const segHasReading = seg.words.some((word) => visibleReading(word) !== undefined);
          return (
            <p
              key={index}
              className={lineClass(
                segHasReading,
                'leading-tight font-bold',
                'gap-x-3 gap-y-1',
                horizontal,
              )}
              style={{ fontSize: currentFontSize }}
            >
              {seg.words.map((word, wi) => (
                <WordToken
                  key={wordKey(word)}
                  word={word}
                  hasReading={segHasReading}
                  reading={visibleReading(word)}
                  isLast={wi === seg.words.length - 1}
                  readingClass="text-[0.4em]"
                  refSetter={(el) => {
                    let refs = wordRefs.current.get(index);
                    if (!refs) {
                      refs = [];
                      wordRefs.current.set(index, refs);
                    }
                    refs[wi] = el;
                  }}
                  style={STYLES.unsung}
                />
              ))}
            </p>
          );
        })}
      </div>

      {nextSeg && (
        <div
          ref={nextContainerRef}
          className="max-w-full rounded-md bg-black/25 px-3 py-1.5 sm:px-4"
          style={{ display: 'none' }}
        >
          <p
            className={lineClass(nextHasReading, 'leading-tight', 'gap-x-2 gap-y-0.5', horizontal)}
            style={{ fontSize: nextFontSize }}
          >
            {nextSeg.words.map((word, wi) => (
              <WordToken
                key={wordKey(word)}
                word={word}
                hasReading={nextHasReading}
                reading={visibleReading(word)}
                isLast={wi === nextSeg.words.length - 1}
                readingClass="text-[0.467em]"
                style={nextLineStyle(word)}
              />
            ))}
          </p>
        </div>
      )}
    </div>
  );
}

export const LyricsDisplay = memo(LyricsDisplayImpl);
