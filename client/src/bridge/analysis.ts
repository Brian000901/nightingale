import type { AnalysisProgressSnapshot } from '@/types/AnalysisProgressSnapshot';
import type { LibraryMenuFilters } from '@/types/LibraryMenuFilters';
import type {
  KaraokeModelInfo,
  PitchReference,
  VoiceScoreResult,
  VoiceStreamChunkScore,
} from '@/types/PitchReference';
import type { ShiftDone } from '@/types/ShiftDone';
import type { SongTarget } from '@/types/SongTarget';

import { invoke, listen } from './runtime';

export const songsByHashes = (hashes: string[]): SongTarget => ({ kind: 'hashes', hashes });
export const songsByFilter = (filters: LibraryMenuFilters): SongTarget => ({
  kind: 'filter',
  filters,
});

export const enqueue = async (target: SongTarget): Promise<number> => {
  return await invoke<number>('enqueue', { target });
};

export const cancelAnalysis = async (target: SongTarget): Promise<number> => {
  return await invoke<number>('cancel_analysis', { target });
};

export const retryAnalysis = async (target: SongTarget): Promise<number> => {
  return await invoke<number>('retry_analysis', { target });
};

export const getAnalysisProgress = async (): Promise<Record<string, AnalysisProgressSnapshot>> => {
  return await invoke<Record<string, AnalysisProgressSnapshot>>('get_analysis_progress');
};

export const onAnalysisProgress = async (
  cb: (payload: AnalysisProgressSnapshot) => void,
): Promise<() => void> => {
  return await listen<AnalysisProgressSnapshot>('analysis-progress', ({ payload }) => cb(payload));
};

export const deleteSongCache = async (target: SongTarget): Promise<number> => {
  return await invoke<number>('delete_song_cache', { target });
};

export const reanalyzeTranscript = async (
  target: SongTarget,
  language?: string,
): Promise<number> => {
  return await invoke<number>('reanalyze_transcript', { target, language });
};

export const reanalyzeFull = async (target: SongTarget): Promise<number> => {
  return await invoke<number>('reanalyze_full', { target });
};

export const realign = async (target: SongTarget, language?: string): Promise<number> => {
  return await invoke<number>('realign', { target, language });
};

export const reanalyzeForceTranscribe = async (target: SongTarget): Promise<number> => {
  return await invoke<number>('reanalyze_force_transcribe', { target });
};

export const refreshMetadata = async (target: SongTarget): Promise<number> => {
  return await invoke<number>('refresh_metadata', { target });
};

export const shiftTempo = async (fileHash: string, tempo: number): Promise<void> => {
  return await invoke<void>('shift_tempo', { fileHash, tempo });
};

export const shiftKey = async (
  fileHash: string,
  key: string,
  pitchRatio: number,
  keyOffset: number,
): Promise<void> => {
  return await invoke<void>('shift_key', { fileHash, key, pitchRatio, keyOffset });
};

export const onShiftKeyDone = async (cb: (payload: ShiftDone) => void): Promise<() => void> => {
  return await listen<ShiftDone>('shift-key-done', ({ payload }) => cb(payload));
};

export const onShiftTempoDone = async (cb: (payload: ShiftDone) => void): Promise<() => void> => {
  return await listen<ShiftDone>('shift-tempo-done', ({ payload }) => cb(payload));
};

export const loadPitchReference = async (fileHash: string): Promise<PitchReference | null> => {
  return await invoke<PitchReference | null>('load_pitch_reference', { fileHash });
};

export const scoreVoiceRecording = async (
  fileHash: string,
  voicePath: string,
  keyOffset = 0,
): Promise<VoiceScoreResult> => {
  return await invoke<VoiceScoreResult>('score_voice_recording', {
    fileHash,
    voicePath,
    keyOffset,
  });
};

export const scoreVoiceStreamChunk = async (
  fileHash: string,
  pcmF32: readonly number[],
  sampleRate: number,
  startSec: number,
  keyOffset = 0,
): Promise<VoiceStreamChunkScore> => {
  return await invoke<VoiceStreamChunkScore>('score_voice_stream_chunk', {
    fileHash,
    pcmF32,
    sampleRate,
    startSec,
    keyOffset,
  });
};

export const listKaraokeModels = async (): Promise<readonly KaraokeModelInfo[]> => {
  return await invoke<readonly KaraokeModelInfo[]>('list_karaoke_models');
};

export const downloadKaraokeModel = async (
  modelId: string,
): Promise<{ readonly status: string; readonly model_id: string }> => {
  return await invoke<{ readonly status: string; readonly model_id: string }>(
    'download_karaoke_model',
    { modelId },
  );
};
