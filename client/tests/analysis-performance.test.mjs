import assert from 'node:assert/strict';
import { test } from 'node:test';

import { analysisIntervals } from '../src/features/remote/analysis-performance.ts';

test('concurrent intervals share the attempt clock without adding stage durations', () => {
  const events = [
    { at_seconds: 7, data: { seconds: 6 } },
    { at_seconds: 4, data: { seconds: 3, background: true } },
    { at_seconds: 7.5, data: { seconds: 0.5, timing_kind: 'wait' } },
    { at_seconds: 8, data: { overlap_seconds: 3 } },
  ];
  const { total, intervals } = analysisIntervals(events, 8);
  assert.equal(total, 8);
  assert.deepEqual(
    intervals.map(({ start, end, kind }) => [start, end, kind]),
    [
      [1, 7, 'work'],
      [1, 4, 'background'],
      [7, 7.5, 'wait'],
    ],
  );
});

test('invalid or legacy intervals are bounded by the attempt wall clock', () => {
  const { intervals } = analysisIntervals(
    [
      { at_seconds: 2, data: { seconds: 5 } },
      { at_seconds: 20, data: { seconds: 1 } },
      { at_seconds: 1, data: { seconds: -1 } },
    ],
    8,
  );
  assert.deepEqual(
    intervals.map(({ start, end }) => [start, end]),
    [[0, 2]],
  );
});
