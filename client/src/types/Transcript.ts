import type { CharPitchSummary, PitchRun } from './PitchReference';

export type Word = {
  word: string;
  start: number;
  end: number;
  score?: number;
  estimated?: boolean;
  reading?: string;
  chars?: readonly CharPitchSummary[];
};

export type Segment = {
  text: string;
  start: number;
  end: number;
  words: Word[];
};

export type LyricsVerificationMeta = {
  verdict?: string;
  mean_similarity?: number;
  engine?: string;
};

export type Transcript = {
  language: string;
  segments: Segment[];
  source?: string;
  pitch_runs?: readonly PitchRun[];
  lyrics_verification?: LyricsVerificationMeta;
};

export type AudioPaths = {
  instrumental: string;
  vocals: string | null;
};
