import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { pathToFileURL } from 'node:url';

/**
 * Lightweight TS-to-ESM loader for Node 18 (no node_modules required) so the
 * test suite executes the real `score-engine.ts` source verbatim.
 */
async function loadScoreEngine() {
  const tsPath = path.resolve(
    path.dirname(new URL(import.meta.url).pathname),
    '../src/features/playback/lib/pitch/score-engine.ts',
  );
  let src = fs.readFileSync(tsPath, 'utf8');
  // Strip `import type ...;`
  src = src.replace(/^import type .*?;\s*$/gm, '');
  // Strip class field declarations (`private readonly ...;`)
  src = src.replace(/^\s*private\s+(?:readonly\s+)?(\w+)\s*:\s*[^=;]+;\s*$/gm, '');
  src = src.replace(/^\s*private\s+(?:readonly\s+)?(\w+)\s*=\s*/gm, '  $1 = ');
  // Strip inline return type annotations & parameter type annotations
  src = src.replace(/\):\s*\{[^}]+\}\s*\{/g, ') {');
  src = src.replace(/\):\s*['A-Za-z0-9_|<>\s\[\]()]+(?=\s*\{)/g, ')');
  src = src.replace(/(\w+)\s*:\s*readonly\s+\([^)]+\)\[\]/g, '$1');
  src = src.replace(/(\w+)\s*:\s*PitchReference/g, '$1');
  src = src.replace(/(\w+)\s*:\s*number\s*\|\s*null/g, '$1');
  src = src.replace(/(\w+)\s*:\s*number/g, '$1');
  src = src.replace(/new Set<[^>]+>\(\)/g, 'new Set()');

  const tmpFile = path.join(os.tmpdir(), `score-engine-test-${process.pid}.mjs`);
  fs.writeFileSync(tmpFile, src, 'utf8');
  const mod = await import(pathToFileURL(tmpFile).href);
  fs.unlinkSync(tmpFile);
  return mod;
}

const engine = await loadScoreEngine();

const SAMPLE_REF = {
  version: 1,
  extractor: 'rmvpe',
  fps: 50,
  hop_sec: 0.02,
  duration_sec: 0.2,
  // 10 frames at 50 Hz: frames 0-1 unvoiced, frames 2-7 voiced A4 (MIDI 69), frames 8-9 unvoiced
  midi: [null, null, 69, 69, 69, 69, 69, 69, null, null],
  voicing: [false, false, true, true, true, true, true, true, false, false],
};

test('lookupReferenceMidiAtTime respects 50 Hz framing, keyOffset, and unvoiced silence', () => {
  assert.equal(engine.lookupReferenceMidiAtTime(SAMPLE_REF, 0.0), null);
  assert.equal(engine.lookupReferenceMidiAtTime(SAMPLE_REF, 0.02), null);
  assert.equal(engine.lookupReferenceMidiAtTime(SAMPLE_REF, 0.04), 69);
  assert.equal(engine.lookupReferenceMidiAtTime(SAMPLE_REF, 0.04, 2), 71);
  assert.equal(engine.lookupReferenceMidiAtTime(SAMPLE_REF, 0.16), null);
  assert.equal(engine.lookupReferenceMidiAtTime(SAMPLE_REF, 9.99), null);
});

test('foldOctaveError scores octave-shifted singing fairly', () => {
  assert.equal(engine.foldOctaveError(0), 0);
  assert.equal(engine.foldOctaveError(12), 0);
  assert.equal(engine.foldOctaveError(-12), 0);
  assert.equal(engine.foldOctaveError(12.25), 0.25);
  assert.equal(engine.foldOctaveError(-11.5), 0.5);
  assert.equal(engine.foldOctaveError(6), 6);
});

test('LiveRmvpeScorer deduplicates high-FPS observations and matches recorded score', () => {
  const live = new engine.LiveRmvpeScorer(SAMPLE_REF, 0);
  const a3Hz = engine.midiToHz(57); // One octave below A4 (69)

  // Observe unvoiced frames — must not affect score or invent pitch
  const u0 = live.observe(0.0, a3Hz);
  assert.equal(u0.refHz, null);
  assert.equal(u0.similarity, 0);

  // Observe voiced frames 2..7 multiple times per 20ms frame (simulating 120fps)
  for (let i = 2; i <= 7; i += 1) {
    const t = i * 0.02;
    const first = live.observe(t, a3Hz);
    const dup = live.observe(t + 0.002, a3Hz);
    assert.ok(first.refHz !== null && Math.abs(first.refHz - 440) < 0.01);
    assert.equal(first.similarity, 1);
    assert.equal(dup.similarity, 1);
  }

  const liveSummary = live.summary();
  assert.equal(liveSummary.score, 100);
  assert.equal(liveSummary.grade, 'S');
  assert.equal(liveSummary.voiced_ref_frames, 6);
  assert.equal(liveSummary.matched_frames, 6);

  // Compare with recorded scorer on identical octave-shifted contour
  const recorded = engine.scoreRecordedPitchFrames(
    SAMPLE_REF,
    [null, null, 57, 57, 57, 57, 57, 57, null, null],
    0,
  );
  assert.equal(recorded.score, liveSummary.score);
  assert.equal(recorded.voiced_ref_frames, liveSummary.voiced_ref_frames);
  assert.equal(recorded.grade, 'S');
});

test('scoreRecordedPitchFrames penalizes off-pitch singing and ignores unvoiced ref frames', () => {
  // 3 semitones off everywhere (outside ZERO_CREDIT_SEMITONES = 2.5)
  const bad = engine.scoreRecordedPitchFrames(
    SAMPLE_REF,
    [60, 60, 72, 72, 72, 72, 72, 72, 60, 60],
    0,
  );
  assert.equal(bad.voiced_ref_frames, 6);
  assert.equal(bad.matched_frames, 0);
  assert.equal(bad.score, 0);
  assert.equal(bad.grade, 'D');

  // Key shift +2 semitones: singing 71 matches shifted reference 69 + 2 = 71
  const shifted = engine.scoreRecordedPitchFrames(
    SAMPLE_REF,
    [null, null, 71, 71, 71, 71, 71, 71, null, null],
    2,
  );
  assert.equal(shifted.score, 100);
  assert.equal(shifted.grade, 'S');
});
