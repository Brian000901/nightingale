import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  selectPlaybackCues,
  overlappingCueIndices,
  previousCueEnd,
} from '../src/features/playback/utils/cue-timeline.ts';

const cue = (start, end) => ({ start, end, text: `${start}-${end}`, words: [] });

test('simultaneous and nested cues display independently, also after seeking', () => {
  const segments = [cue(1, 10), cue(1, 4), cue(5, 7), cue(13, 15)];
  assert.deepEqual([...overlappingCueIndices(segments)], [0, 1, 2]);
  assert.deepEqual(selectPlaybackCues(segments, 2, 0).indices, [0, 1]);
  assert.deepEqual(selectPlaybackCues(segments, 6, 1).indices, [0, 2]);
  assert.deepEqual(selectPlaybackCues(segments, 8, 2), { index: 0, indices: [0], nextIndex: 3 });
  assert.deepEqual(selectPlaybackCues(segments, 2, 3).indices, [0, 1]);
  assert.equal(previousCueEnd(segments, 3), 10);
  assert.equal(selectPlaybackCues(segments, 11, 2).index, 0);
});

test('adjacent cues retain ordinary single-line transitions', () => {
  const segments = [cue(1, 3), cue(3, 5), cue(8, 10)];
  assert.equal(overlappingCueIndices(segments).size, 0);
  assert.deepEqual(selectPlaybackCues(segments, 2, 0), { index: 0, indices: [0], nextIndex: 1 });
  assert.deepEqual(selectPlaybackCues(segments, 4, 2).indices, [1]);
});
