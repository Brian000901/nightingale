/**
 * Pure, measurement-grounded analysis progress helpers:
 * - formatting bytes, transfer speed, ETA, elapsed time, and heartbeat age
 * - resolving determinate vs indeterminate progress display (never fabricating numbers)
 * - reducing live progress events into the authoritative AnalysisQueue cache
 * - persisting and rehydrating progress snapshots across navigation and page reloads
 */

export const PROGRESS_STORAGE_KEY = 'nightingale.analysis.progress.v1';

/**
 * Format a byte count into human-readable units (B, KB, MB, GB).
 * Returns null if value is not a finite non-negative number.
 */
export function formatBytes(bytes) {
  if (typeof bytes !== 'number' || !Number.isFinite(bytes) || bytes < 0) {
    return null;
  }
  if (bytes < 1024) {
    return `${Math.round(bytes)} B`;
  }
  const units = ['KB', 'MB', 'GB', 'TB'];
  let value = bytes / 1024;
  let unitIdx = 0;
  while (value >= 1024 && unitIdx < units.length - 1) {
    value /= 1024;
    unitIdx += 1;
  }
  return `${value >= 100 ? value.toFixed(0) : value.toFixed(1)} ${units[unitIdx]}`;
}

/**
 * Format rolling download speed in bytes/sec (e.g. "12.4 MB/s").
 * Returns null when speed is unknown or invalid.
 */
export function formatSpeed(speedBps) {
  if (typeof speedBps !== 'number' || !Number.isFinite(speedBps) || speedBps < 0) {
    return null;
  }
  const formatted = formatBytes(speedBps);
  return formatted ? `${formatted}/s` : null;
}

/**
 * Format a duration in seconds as "12s", "1m 05s", or "1h 02m".
 * Returns null if unknown.
 */
export function formatDurationSeconds(seconds) {
  if (typeof seconds !== 'number' || !Number.isFinite(seconds) || seconds < 0) {
    return null;
  }
  const total = Math.round(seconds);
  if (total < 60) {
    return `${total}s`;
  }
  const hours = Math.floor(total / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hours > 0) {
    return `${hours}h ${String(mins).padStart(2, '0')}m`;
  }
  return `${mins}m ${String(secs).padStart(2, '0')}s`;
}

/**
 * Format elapsed milliseconds as a human-readable duration.
 */
export function formatElapsedMs(elapsedMs) {
  if (typeof elapsedMs !== 'number' || !Number.isFinite(elapsedMs) || elapsedMs < 0) {
    return null;
  }
  return formatDurationSeconds(elapsedMs / 1000);
}

/**
 * Compute live elapsed milliseconds from snapshot start time and current wall clock.
 * Falls back to snapshot.elapsed_ms when started_at_ms is absent.
 */
export function computeLiveElapsedMs(snapshot, nowMs = Date.now()) {
  if (!snapshot) {
    return 0;
  }
  if (
    snapshot.status === 'running' &&
    typeof snapshot.started_at_ms === 'number' &&
    Number.isFinite(snapshot.started_at_ms)
  ) {
    return Math.max(snapshot.elapsed_ms ?? 0, Math.max(0, nowMs - snapshot.started_at_ms));
  }
  return Math.max(0, snapshot.elapsed_ms ?? 0);
}

/**
 * Compute how many milliseconds have elapsed since the last backend update/heartbeat.
 */
export function computeHeartbeatAgeMs(snapshot, nowMs = Date.now()) {
  if (!snapshot || typeof snapshot.updated_at_ms !== 'number' || !Number.isFinite(snapshot.updated_at_ms)) {
    return null;
  }
  return Math.max(0, nowMs - snapshot.updated_at_ms);
}

/**
 * Resolve the bar percent and indeterminate state strictly from measured fields.
 * Never fabricates or guesses percentages when totals are unknown.
 */
export function resolveProgressDisplay(snapshot, fallbackOverallPct = null) {
  if (!snapshot) {
    if (typeof fallbackOverallPct === 'number' && Number.isFinite(fallbackOverallPct)) {
      const clamped = Math.max(0, Math.min(100, Math.round(fallbackOverallPct)));
      return {
        overallPct: clamped,
        barPct: clamped,
        indeterminate: false,
      };
    }
    return {
      overallPct: null,
      barPct: null,
      indeterminate: true,
    };
  }

  const overallPct =
    typeof snapshot.overall_pct === 'number' && Number.isFinite(snapshot.overall_pct)
      ? Math.max(0, Math.min(100, Math.round(snapshot.overall_pct)))
      : null;

  const hasMeasuredStagePct =
    typeof snapshot.stage_pct === 'number' && Number.isFinite(snapshot.stage_pct);

  const isIndeterminate =
    snapshot.status === 'running' &&
    (Boolean(snapshot.indeterminate) || (!hasMeasuredStagePct && overallPct === null));

  const barPct = isIndeterminate
    ? null
    : hasMeasuredStagePct
      ? Math.max(0, Math.min(100, Math.round(snapshot.stage_pct)))
      : overallPct;

  return {
    overallPct,
    barPct,
    indeterminate: isIndeterminate,
  };
}

/**
 * Apply a single real-time AnalysisProgressSnapshot event onto an AnalysisQueue state.
 * - Updates `entries` and `progress` consistently.
 * - Clears stale errors when transitioning to queued/running/completed/cancelled.
 * - Removes completed/cancelled jobs from `entries` while keeping their terminal snapshot.
 */
export function applyProgressSnapshot(queue, snapshot) {
  const prevEntries = queue?.entries ?? {};
  const prevProgress = queue?.progress ?? {};
  const nextEntries = { ...prevEntries };
  const nextProgress = { ...prevProgress };

  const hash = snapshot.file_hash;
  const cleanedSnapshot =
    snapshot.status === 'failed'
      ? snapshot
      : {
          ...snapshot,
          error: null,
          error_stage: null,
          error_model: null,
        };

  nextProgress[hash] = cleanedSnapshot;

  switch (cleanedSnapshot.status) {
    case 'queued':
      nextEntries[hash] = 'Queued';
      break;
    case 'running': {
      const prevEntry = prevEntries[hash];
      const prevPct =
        typeof prevEntry === 'object' && prevEntry !== null && 'Analyzing' in prevEntry
          ? prevEntry.Analyzing
          : 0;
      const pct =
        typeof cleanedSnapshot.overall_pct === 'number' &&
        Number.isFinite(cleanedSnapshot.overall_pct)
          ? Math.max(0, Math.min(100, Math.round(cleanedSnapshot.overall_pct)))
          : prevPct;
      nextEntries[hash] = { Analyzing: pct };
      break;
    }
    case 'failed':
      nextEntries[hash] = {
        Failed: cleanedSnapshot.error || cleanedSnapshot.message || 'Analysis failed',
      };
      break;
    case 'completed':
    case 'cancelled':
      delete nextEntries[hash];
      break;
    default:
      break;
  }

  return {
    entries: nextEntries,
    progress: nextProgress,
  };
}

/**
 * Clear stale error state for a song when retry or a fresh analysis starts.
 */
export function clearErrorForRetry(queue, fileHash, nowMs = Date.now()) {
  const queuedSnapshot = {
    file_hash: fileHash,
    status: 'queued',
    overall_pct: null,
    stage: null,
    stage_label: null,
    stage_status: 'queued',
    stage_pct: null,
    indeterminate: false,
    items_done: null,
    items_total: null,
    substage: null,
    model_id: null,
    model_name: null,
    downloaded_bytes: null,
    total_bytes: null,
    speed_bps: null,
    eta_seconds: null,
    message: '',
    started_at_ms: null,
    updated_at_ms: nowMs,
    elapsed_ms: 0,
    heartbeat: false,
    error: null,
    error_stage: null,
    error_model: null,
  };
  return applyProgressSnapshot(queue, queuedSnapshot);
}

/**
 * Persist current progress snapshots into sessionStorage (or a custom Storage mock)
 * so navigating away/back or reloading immediately has last-known state before
 * the authoritative backend fetch resolves.
 */
export function persistAnalysisProgress(progressMap, storage) {
  const store = storage ?? (typeof sessionStorage !== 'undefined' ? sessionStorage : null);
  if (!store || !progressMap) {
    return;
  }
  try {
    // Only persist active or failed snapshots; prune old completed/cancelled entries.
    const compact = {};
    for (const [hash, snap] of Object.entries(progressMap)) {
      if (snap && (snap.status === 'queued' || snap.status === 'running' || snap.status === 'failed')) {
        compact[hash] = snap;
      }
    }
    store.setItem(PROGRESS_STORAGE_KEY, JSON.stringify(compact));
  } catch {
    // Storage quota or restricted browsing context — ignore safely.
  }
}

/**
 * Load persisted progress snapshots from sessionStorage (or a custom Storage mock).
 */
export function loadPersistedAnalysisProgress(storage) {
  const store = storage ?? (typeof sessionStorage !== 'undefined' ? sessionStorage : null);
  if (!store) {
    return {};
  }
  try {
    const raw = store.getItem(PROGRESS_STORAGE_KEY);
    if (!raw) {
      return {};
    }
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    return {};
  }
}

/**
 * Rehydrate an AnalysisQueue from authoritative backend data, preserving newer
 * live stream snapshots for the same active job and dropping stale entries that
 * are no longer in the backend queue.
 */
export function rehydrateAnalysisQueue(backendQueue, cachedProgress = {}) {
  const entries = { ...(backendQueue?.entries ?? {}) };
  const backendProgress = backendQueue?.progress ?? {};
  const mergedProgress = {};

  // Authoritative backend snapshots always win unless cached has a strictly newer
  // timestamp for a still-running job (race between HTTP fetch and WS event).
  for (const [hash, snap] of Object.entries(backendProgress)) {
    const cached = cachedProgress[hash];
    if (
      cached &&
      snap &&
      cached.status === 'running' &&
      snap.status === 'running' &&
      typeof cached.updated_at_ms === 'number' &&
      typeof snap.updated_at_ms === 'number' &&
      cached.updated_at_ms > snap.updated_at_ms
    ) {
      mergedProgress[hash] = cached;
    } else if (snap) {
      mergedProgress[hash] = snap;
    }
  }

  // Only keep cached snapshots for hashes that are still active in backend entries.
  for (const hash of Object.keys(entries)) {
    if (!mergedProgress[hash] && cachedProgress[hash]) {
      mergedProgress[hash] = cachedProgress[hash];
    }
  }

  return {
    entries,
    progress: mergedProgress,
  };
}
