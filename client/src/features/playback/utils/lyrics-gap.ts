import { t } from '@/i18n';
import type { Segment } from '@/types/Transcript';

import { GAP_THRESHOLD_SEC, previousCueEnd } from './cue-timeline';

export {
  LYRICS_LEAD,
  WORD_HIGHLIGHT_LEAD,
  SEGMENT_LINGER,
  GAP_THRESHOLD_SEC,
  BUBBLE_COUNTDOWN_SEC,
  findCurrentSegment,
} from './cue-timeline';

export function computeLyricGapCaption(
  segments: Segment[],
  time: number,
  segIdx: number,
): string | null {
  const seg = segments.at(segIdx);
  if (!seg) {
    return null;
  }

  // Intro gaps do not get a HUD caption.
  if (segIdx === 0) {
    return null;
  }

  const gapBefore = seg.start - previousCueEnd(segments, segIdx);
  const timeUntil = seg.start - time;
  const inGap = gapBefore >= GAP_THRESHOLD_SEC && timeUntil > 0;
  if (!inGap) {
    return null;
  }

  return t('playback.lyrics.nextIn', { seconds: Math.ceil(timeUntil) });
}
