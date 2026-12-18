/**
 * Official Miyoria-compatible pitch scoring engine for Nightingale.
 *
 * Works identically for:
 *  - Realtime microphone singing (`LiveRmvpeScorer`), evaluated frame-by-frame
 *    against the song's 50 Hz RMVPE `PitchReference`, and
 *  - Recorded performances (`scoreRecordedPitchFrames`), evaluated over a full
 *    extracted vocal pitch contour.
 *
 * Design guarantees:
 *  - Octave-invariant comparison (singing an octave higher or lower is folded
 *    into [-6, +6] semitones so all vocal ranges are scored fairly).
 *  - Unvoiced reference regions (null MIDI) never award or penalize points.
 *  - Key-shift aware (`keyOffset` in semitones shifts the reference pitch).
 */

import type { PitchReference, VoiceScoreResult } from '@/types/PitchReference';

const A4_HZ = 440;
const A4_MIDI = 69;

/** Tolerance (in semitones) for full 100% frame credit. */
export const FULL_CREDIT_SEMITONES = 0.5;
/** Tolerance (in semitones) where frame credit smoothly reaches 0%. */
export const ZERO_CREDIT_SEMITONES = 2.5;

export function hzToMidi(hz: number): number | null {
  if (!Number.isFinite(hz) || hz <= 0) {
    return null;
  }
  return A4_MIDI + 12 * Math.log2(hz / A4_HZ);
}

export function midiToHz(midi: number): number {
  return A4_HZ * Math.pow(2, (midi - A4_MIDI) / 12);
}

/**
 * Fold raw semitone difference into [-6, +6] so singing an octave above or
 * below the original vocalist is scored fairly.
 */
export function foldOctaveError(diffSemitones: number): number {
  let wrapped = ((diffSemitones + 6) % 12 + 12) % 12 - 6;
  if (wrapped <= -6) {
    wrapped += 12;
  }
  return Math.abs(wrapped);
}

/**
 * Map absolute octave-folded semitone error into a [0, 1] per-frame accuracy.
 */
export function frameAccuracyFromSemitoneError(absErr: number): number {
  if (!Number.isFinite(absErr) || absErr < 0) {
    return 0;
  }
  if (absErr <= FULL_CREDIT_SEMITONES) {
    return 1;
  }
  if (absErr >= ZERO_CREDIT_SEMITONES) {
    return 0;
  }
  const span = ZERO_CREDIT_SEMITONES - FULL_CREDIT_SEMITONES;
  return 1 - (absErr - FULL_CREDIT_SEMITONES) / span;
}

/**
 * Look up the reference MIDI pitch at `timeSec` from a 50 Hz RMVPE
 * `PitchReference`, applying `keyOffset` (semitones). Returns `null` for
 * out-of-bounds or unvoiced frames — never invents pitch in unvoiced regions.
 */
export function lookupReferenceMidiAtTime(
  ref: PitchReference,
  timeSec: number,
  keyOffset = 0,
): number | null {
  if (!Number.isFinite(timeSec) || timeSec < 0 || ref.midi.length === 0) {
    return null;
  }
  const hop = ref.hop_sec > 0 ? ref.hop_sec : ref.fps > 0 ? 1 / ref.fps : 0.02;
  const idx = Math.round(timeSec / hop);
  if (idx < 0 || idx >= ref.midi.length) {
    return null;
  }
  const baseMidi = ref.midi[idx];
  if (baseMidi === null || baseMidi === undefined || !Number.isFinite(baseMidi)) {
    return null;
  }
  if (ref.voicing !== undefined && ref.voicing[idx] === false) {
    return null;
  }
  return baseMidi + keyOffset;
}

export function gradeFromScore(score: number): 'S' | 'A' | 'B' | 'C' | 'D' {
  if (score >= 90) {
    return 'S';
  }
  if (score >= 80) {
    return 'A';
  }
  if (score >= 70) {
    return 'B';
  }
  if (score >= 60) {
    return 'C';
  }
  return 'D';
}

/**
 * Realtime frame-by-frame scorer against a 50 Hz RMVPE `PitchReference`.
 * Deduplicates frames by reference frame index so high-FPS render loops do
 * not double-count the same 20 ms frame.
 */
export class LiveRmvpeScorer {
  private readonly ref: PitchReference;
  private readonly keyOffset: number;
  private readonly hopSec: number;
  private readonly seenFrames = new Set<number>();
  private creditSum = 0;
  private errorSum = 0;
  private matchedFrames = 0;
  private evaluatedRefFrames = 0;

  constructor(ref: PitchReference, keyOffset = 0) {
    this.ref = ref;
    this.keyOffset = keyOffset;
    this.hopSec = ref.hop_sec > 0 ? ref.hop_sec : ref.fps > 0 ? 1 / ref.fps : 0.02;
  }

  /**
   * Evaluate the singer's live microphone pitch (`micHz`) at `referenceTimeSec`.
   * Returns `{ refHz, similarity }` for UI pitch-graph rendering.
   */
  observe(
    referenceTimeSec: number,
    micHz: number | null,
  ): { readonly refHz: number | null; readonly similarity: number } {
    const refMidi = lookupReferenceMidiAtTime(this.ref, referenceTimeSec, this.keyOffset);
    if (refMidi === null) {
      return { refHz: null, similarity: 0 };
    }
    const refHz = midiToHz(refMidi);
    const frameIdx = Math.round(referenceTimeSec / this.hopSec);
    const userMidi = micHz !== null ? hzToMidi(micHz) : null;
    const absErr = userMidi !== null ? foldOctaveError(userMidi - refMidi) : null;
    const similarity = absErr !== null ? frameAccuracyFromSemitoneError(absErr) : 0;

    if (!this.seenFrames.has(frameIdx)) {
      this.seenFrames.add(frameIdx);
      this.evaluatedRefFrames += 1;
      if (absErr !== null) {
        this.creditSum += similarity;
        this.errorSum += absErr;
        if (similarity > 0) {
          this.matchedFrames += 1;
        }
      }
    }

    return { refHz, similarity };
  }

  /** Current 0-100 official karaoke score. */
  score(): number {
    if (this.evaluatedRefFrames === 0) {
      return 0;
    }
    return Math.round((this.creditSum / this.evaluatedRefFrames) * 100);
  }

  summary(): VoiceScoreResult {
    const score = this.score();
    return {
      score,
      grade: gradeFromScore(score),
      accuracy_pct:
        this.evaluatedRefFrames > 0
          ? Number(((this.creditSum / this.evaluatedRefFrames) * 100).toFixed(2))
          : 0,
      voiced_ref_frames: this.evaluatedRefFrames,
      matched_frames: this.matchedFrames,
      mean_abs_semitone_error:
        this.matchedFrames > 0 ? Number((this.errorSum / this.matchedFrames).toFixed(3)) : null,
      key_offset: this.keyOffset,
      extractor: this.ref.extractor ?? 'rmvpe',
    };
  }
}

/**
 * Score a full recorded vocal performance (50 Hz MIDI array aligned with the
 * reference timeline) against the song's RMVPE `PitchReference`.
 */
export function scoreRecordedPitchFrames(
  ref: PitchReference,
  userMidiFrames: readonly (number | null)[],
  keyOffset = 0,
): VoiceScoreResult {
  const len = ref.midi.length;
  let voicedRef = 0;
  let matched = 0;
  let creditSum = 0;
  let errorSum = 0;

  for (let i = 0; i < len; i += 1) {
    const baseMidi = ref.midi[i];
    if (baseMidi === null || baseMidi === undefined || !Number.isFinite(baseMidi)) {
      continue;
    }
    if (ref.voicing !== undefined && ref.voicing[i] === false) {
      continue;
    }
    voicedRef += 1;
    const userMidi = i < userMidiFrames.length ? userMidiFrames[i] : null;
    if (userMidi === null || userMidi === undefined || !Number.isFinite(userMidi)) {
      continue;
    }
    const err = foldOctaveError(userMidi - (baseMidi + keyOffset));
    const acc = frameAccuracyFromSemitoneError(err);
    creditSum += acc;
    errorSum += err;
    if (acc > 0) {
      matched += 1;
    }
  }

  const accuracyPct = voicedRef > 0 ? (creditSum / voicedRef) * 100 : 0;
  const score = Math.round(accuracyPct);
  return {
    score,
    grade: gradeFromScore(score),
    accuracy_pct: Number(accuracyPct.toFixed(2)),
    voiced_ref_frames: voicedRef,
    matched_frames: matched,
    mean_abs_semitone_error: matched > 0 ? Number((errorSum / matched).toFixed(3)) : null,
    key_offset: keyOffset,
    extractor: ref.extractor ?? 'rmvpe',
  };
}
