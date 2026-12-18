import assert from 'node:assert/strict';
import test from 'node:test';

import {
  PROGRESS_STORAGE_KEY,
  applyProgressSnapshot,
  clearErrorForRetry,
  computeHeartbeatAgeMs,
  computeLiveElapsedMs,
  formatBytes,
  formatDurationSeconds,
  formatElapsedMs,
  formatSpeed,
  loadPersistedAnalysisProgress,
  persistAnalysisProgress,
  rehydrateAnalysisQueue,
  resolveProgressDisplay,
} from '../src/features/library/lib/analysis-progress.js';

function createMemoryStorage() {
  const store = new Map();
  return {
    getItem: (key) => (store.has(key) ? store.get(key) : null),
    setItem: (key, value) => {
      store.set(key, String(value));
    },
  };
}

test('byte, speed, ETA, and elapsed formatters handle valid and unknown values', () => {
  assert.equal(formatBytes(null), null);
  assert.equal(formatBytes(undefined), null);
  assert.equal(formatBytes(512), '512 B');
  assert.equal(formatBytes(1024 * 1024 * 12.5), '12.5 MB');
  assert.equal(formatSpeed(1024 * 1024 * 5.2), '5.2 MB/s');
  assert.equal(formatSpeed(null), null);
  assert.equal(formatDurationSeconds(42), '42s');
  assert.equal(formatDurationSeconds(125), '2m 05s');
  assert.equal(formatDurationSeconds(null), null);
  assert.equal(formatElapsedMs(65_000), '1m 05s');
});

test('resolveProgressDisplay uses indeterminate only when total/percent is unknown and never fakes numbers', () => {
  const unknown = resolveProgressDisplay({
    file_hash: 'song1',
    status: 'running',
    overall_pct: null,
    stage: 'separation',
    stage_label: 'Separation',
    stage_status: 'running',
    stage_pct: null,
    indeterminate: true,
    items_done: null,
    items_total: null,
    substage: 'downloading',
    model_id: 'melband_roformer',
    model_name: 'Mel-Band RoFormer',
    downloaded_bytes: 1048576,
    total_bytes: null,
    speed_bps: 524288,
    eta_seconds: null,
    message: 'Downloading...',
    started_at_ms: 1000,
    updated_at_ms: 2000,
    elapsed_ms: 1000,
    heartbeat: false,
    error: null,
    error_stage: null,
    error_model: null,
  });
  assert.equal(unknown.indeterminate, true);
  assert.equal(unknown.overallPct, null);
  assert.equal(unknown.barPct, null);

  // As soon as total becomes known -> switches cleanly to determinate
  const known = resolveProgressDisplay({
    file_hash: 'song1',
    status: 'running',
    overall_pct: 27,
    stage: 'separation',
    stage_label: 'Separation',
    stage_status: 'running',
    stage_pct: 50,
    indeterminate: false,
    items_done: null,
    items_total: null,
    substage: 'downloading',
    model_id: 'melband_roformer',
    model_name: 'Mel-Band RoFormer',
    downloaded_bytes: 500,
    total_bytes: 1000,
    speed_bps: 250,
    eta_seconds: 2,
    message: 'Downloading...',
    started_at_ms: 1000,
    updated_at_ms: 3000,
    elapsed_ms: 2000,
    heartbeat: false,
    error: null,
    error_stage: null,
    error_model: null,
  });
  assert.equal(known.indeterminate, false);
  assert.equal(known.overallPct, 27);
  assert.equal(known.barPct, 50);
});

test('elapsed time and heartbeat age derive from backend timestamps', () => {
  const snap = {
    status: 'running',
    started_at_ms: 10_000,
    updated_at_ms: 14_000,
    elapsed_ms: 4_000,
  };
  assert.equal(computeLiveElapsedMs(snap, 16_500), 6_500);
  assert.equal(computeHeartbeatAgeMs(snap, 16_500), 2_500);
});

test('applyProgressSnapshot handles stage transitions, cancel, error display, and stale error clearing on retry', () => {
  let queue = { entries: {}, progress: {} };

  // 1. Running download with known progress
  queue = applyProgressSnapshot(queue, {
    file_hash: 'h1',
    status: 'running',
    overall_pct: 32,
    stage: 'separation',
    stage_label: 'Separation',
    stage_status: 'running',
    stage_pct: 60,
    indeterminate: false,
    items_done: null,
    items_total: null,
    substage: 'downloading',
    model_id: 'melband_roformer',
    model_name: 'Mel-Band RoFormer',
    downloaded_bytes: 600,
    total_bytes: 1000,
    speed_bps: 100,
    eta_seconds: 4,
    message: 'Downloading MelBandRoformer.ckpt',
    started_at_ms: 1000,
    updated_at_ms: 2000,
    elapsed_ms: 1000,
    heartbeat: false,
    error: null,
    error_stage: null,
    error_model: null,
  });
  assert.deepEqual(queue.entries.h1, { Analyzing: 32 });
  assert.equal(queue.progress.h1.model_name, 'Mel-Band RoFormer');

  // 2. Failure preserves specific error, stage, and model
  queue = applyProgressSnapshot(queue, {
    ...queue.progress.h1,
    status: 'failed',
    error: 'SHA-256 mismatch',
    error_stage: 'separation',
    error_model: 'Mel-Band RoFormer',
    message: 'SHA-256 mismatch',
  });
  assert.deepEqual(queue.entries.h1, { Failed: 'SHA-256 mismatch' });
  assert.equal(queue.progress.h1.error_stage, 'separation');
  assert.equal(queue.progress.h1.error_model, 'Mel-Band RoFormer');

  // 3. Retry clears stale error immediately
  queue = clearErrorForRetry(queue, 'h1', 5000);
  assert.equal(queue.entries.h1, 'Queued');
  assert.equal(queue.progress.h1.error, null);
  assert.equal(queue.progress.h1.error_stage, null);
  assert.equal(queue.progress.h1.error_model, null);

  // 4. Cancel removes active queue entry cleanly
  queue = applyProgressSnapshot(queue, {
    ...queue.progress.h1,
    status: 'cancelled',
    message: 'Analysis cancelled',
  });
  assert.equal('h1' in queue.entries, false);
  assert.equal(queue.progress.h1.status, 'cancelled');
});

test('progress persists across navigation/reload and rehydrates authoritatively from backend', () => {
  const storage = createMemoryStorage();
  const runningSnap = {
    file_hash: 'songA',
    status: 'running',
    overall_pct: 56,
    stage: 'pitch',
    stage_label: 'Pitch extraction',
    stage_status: 'running',
    stage_pct: 40,
    indeterminate: false,
    items_done: 2,
    items_total: 5,
    substage: 'processing',
    model_id: 'rmvpe',
    model_name: 'RMVPE Pitch Extractor',
    downloaded_bytes: null,
    total_bytes: null,
    speed_bps: null,
    eta_seconds: null,
    message: 'Applying loudness gate...',
    started_at_ms: 1000,
    updated_at_ms: 5000,
    elapsed_ms: 4000,
    heartbeat: false,
    error: null,
    error_stage: null,
    error_model: null,
  };

  persistAnalysisProgress(
    {
      songA: runningSnap,
      songDone: { ...runningSnap, file_hash: 'songDone', status: 'completed' },
    },
    storage,
  );

  // Completed entries are pruned from storage; active entry survives reload/navigation.
  const loaded = loadPersistedAnalysisProgress(storage);
  assert.ok(loaded.songA);
  assert.equal(loaded.songDone, undefined);
  assert.ok(storage.getItem(PROGRESS_STORAGE_KEY));

  // Returning to page rehydrates from backend authoritative snapshot (newer backend wins)
  const backendQueue = {
    entries: { songA: { Analyzing: 72 } },
    progress: {
      songA: {
        ...runningSnap,
        overall_pct: 72,
        stage: 'alignment',
        stage_pct: 60,
        updated_at_ms: 9000,
      },
    },
  };
  const rehydrated = rehydrateAnalysisQueue(backendQueue, loaded);
  assert.equal(rehydrated.progress.songA.stage, 'alignment');
  assert.equal(rehydrated.progress.songA.overall_pct, 72);
  assert.deepEqual(rehydrated.entries.songA, { Analyzing: 72 });
});
