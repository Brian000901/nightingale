import test from 'node:test';
import assert from 'node:assert/strict';
import { autoContinueSeconds, queueContinuationState, shouldCountDown } from '../src/features/playback/lib/queue-continuation.ts';

test('countdown defaults to five and can be configured in whole seconds', () => {
  for (const value of [null, undefined, NaN, Infinity, '10']) {
    assert.equal(autoContinueSeconds(value), 5);
  }
  assert.equal(autoContinueSeconds(10), 10);
  assert.equal(autoContinueSeconds(0), 1);
  assert.equal(autoContinueSeconds(100), 60);
  assert.equal(autoContinueSeconds(2.8), 3);
});

test('ready queue entries take precedence over other pending imports', () => {
  assert.equal(queueContinuationState(1, undefined), 'ready');
  assert.equal(queueContinuationState(1, [{ status: 'analyzing' }]), 'ready');
});

test('not-ready imports wait instead of exiting playback', () => {
  for (const status of ['queued', 'downloading', 'waiting_analysis', 'analyzing']) {
    assert.equal(queueContinuationState(0, [{ status }]), 'waiting');
  }
  assert.equal(queueContinuationState(0, [{ status: 'failed' }]), 'empty');
  assert.equal(queueContinuationState(0, []), 'empty');
  assert.equal(queueContinuationState(0, undefined), 'checking');
  assert.equal(queueContinuationState(undefined, []), 'checking');
});

test('countdown fires only with open results and a ready song', () => {
  const ready = { open: true, enabled: true, hasNext: true, setupOpen: false, starting: false, alreadyFired: false };
  assert.equal(shouldCountDown(ready), true);
  for (const key of Object.keys(ready)) {
    assert.equal(shouldCountDown({ ...ready, [key]: !ready[key] }), false, key);
  }
});
