import type { AnalysisProgressSnapshot } from '@/types/AnalysisProgressSnapshot';
import type { AnalysisQueue } from '@/types/AnalysisQueue';

export declare const PROGRESS_STORAGE_KEY: string;

export type ProgressDisplayState = {
  overallPct: number | null;
  barPct: number | null;
  indeterminate: boolean;
};

export declare function formatBytes(bytes: number | null | undefined): string | null;
export declare function formatSpeed(speedBps: number | null | undefined): string | null;
export declare function formatDurationSeconds(seconds: number | null | undefined): string | null;
export declare function formatElapsedMs(elapsedMs: number | null | undefined): string | null;
export declare function computeLiveElapsedMs(
  snapshot: AnalysisProgressSnapshot | null | undefined,
  nowMs?: number,
): number;
export declare function computeHeartbeatAgeMs(
  snapshot: AnalysisProgressSnapshot | null | undefined,
  nowMs?: number,
): number | null;
export declare function resolveProgressDisplay(
  snapshot: AnalysisProgressSnapshot | null | undefined,
  fallbackOverallPct?: number | null,
): ProgressDisplayState;
export declare function applyProgressSnapshot(
  queue: AnalysisQueue | undefined,
  snapshot: AnalysisProgressSnapshot,
): AnalysisQueue;
export declare function clearErrorForRetry(
  queue: AnalysisQueue | undefined,
  fileHash: string,
  nowMs?: number,
): AnalysisQueue;
export declare function persistAnalysisProgress(
  progressMap: Record<string, AnalysisProgressSnapshot> | undefined,
  storage?: Pick<Storage, 'getItem' | 'setItem'>,
): void;
export declare function loadPersistedAnalysisProgress(
  storage?: Pick<Storage, 'getItem' | 'setItem'>,
): Record<string, AnalysisProgressSnapshot>;
export declare function rehydrateAnalysisQueue(
  backendQueue: AnalysisQueue,
  cachedProgress?: Record<string, AnalysisProgressSnapshot>,
): AnalysisQueue;
