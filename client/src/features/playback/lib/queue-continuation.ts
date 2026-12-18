/** The host and remote settings share this bounded, integer-second delay. */
export const DEFAULT_AUTO_CONTINUE_SECONDS = 5;
export const MIN_AUTO_CONTINUE_SECONDS = 1;
export const MAX_AUTO_CONTINUE_SECONDS = 60;

export function autoContinueSeconds(value: unknown): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return DEFAULT_AUTO_CONTINUE_SECONDS;
  }
  return Math.min(MAX_AUTO_CONTINUE_SECONDS, Math.max(MIN_AUTO_CONTINUE_SECONDS, Math.round(value)));
}

export type QueueContinuationState = 'ready' | 'waiting' | 'checking' | 'empty';

export function queueContinuationState(
  readyCount: number | undefined,
  requests: readonly { status: string }[] | undefined,
): QueueContinuationState {
  // A ready entry always wins, even if other requests are still preparing.
  if ((readyCount ?? 0) > 0) return 'ready';
  if (requests?.some(({ status }) =>
    ['queued', 'downloading', 'waiting_analysis', 'analyzing'].includes(status))) return 'waiting';
  if (readyCount === undefined || requests === undefined) return 'checking';
  return 'empty';
}

export function shouldCountDown(options: {
  open: boolean;
  enabled: boolean;
  hasNext: boolean;
  setupOpen: boolean;
  starting: boolean;
  alreadyFired: boolean;
}): boolean {
  return options.open && options.enabled && options.hasNext
    && !options.setupOpen && !options.starting && !options.alreadyFired;
}
