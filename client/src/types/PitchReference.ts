/**
 * 50 Hz (20 ms frame) RMVPE pitch reference and scoring types produced by the
 * Python analyzer (`rmvpe_pitch.py`) and consumed by Nightingale's playback
 * scoring engine for both realtime microphone singing and recorded vocals.
 */

export type PitchRun = {
  readonly start_sec: number;
  readonly end_sec: number;
  readonly median_midi: number;
  readonly frames: number;
};

export type PitchReference = {
  readonly version?: number;
  readonly extractor?: string;
  readonly device?: string;
  readonly fps: number;
  readonly hop_sec: number;
  readonly duration_sec: number;
  readonly timestamps_sec?: readonly number[];
  readonly midi: readonly (number | null)[];
  readonly voicing?: readonly boolean[];
  readonly confidence?: readonly number[];
  readonly voiced_ratio?: number;
  readonly runs?: readonly PitchRun[];
};

export type CharPitchSummary = {
  readonly char: string;
  readonly start: number;
  readonly end: number;
  readonly is_space?: boolean;
  readonly is_punct?: boolean;
  readonly median_midi: number | null;
  readonly voiced_frames: number;
  readonly total_frames: number;
  readonly midi_frames?: readonly (number | null)[];
  readonly pitch_reliable?: boolean;
};

export type VoiceScoreResult = {
  readonly score: number;
  readonly grade: 'S' | 'A' | 'B' | 'C' | 'D';
  readonly accuracy_pct: number;
  readonly voiced_ref_frames: number;
  readonly matched_frames: number;
  readonly mean_abs_semitone_error: number | null;
  readonly key_offset: number;
  readonly extractor?: string;
};

export type VoiceStreamChunkScore = {
  readonly start_sec: number;
  readonly frames_evaluated: number;
  readonly frame_scores: readonly number[];
  readonly mean_score: number;
};

export type KaraokeModelInfo = {
  readonly id: string;
  readonly name: string;
  readonly stage: string;
  readonly license: string;
  readonly commercial_ok: boolean;
  readonly installed: boolean;
  readonly size_mb?: number;
  readonly revision?: string;
  readonly note?: string;
};
