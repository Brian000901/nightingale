import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, it } from 'node:test';

import ts from 'typescript';

const sourcePath = resolve(
  import.meta.dirname,
  '../src/features/playback/lib/background-precedence.ts',
);
const sourceCode = readFileSync(sourcePath, 'utf8');
const transpiled = ts.transpileModule(sourceCode, {
  compilerOptions: {
    module: ts.ModuleKind.ESNext,
    target: ts.ScriptTarget.ES2022,
  },
}).outputText;

const moduleUrl = `data:text/javascript;base64,${Buffer.from(transpiled, 'utf8').toString('base64')}`;
const { describeBackgroundSource, resolveErrorFallbackKind, resolveInitialBackgroundKey } =
  await import(moduleUrl);

const baseThemes = [
  { kind: 'shader', id: 'aurora', name: 'Aurora' },
  { kind: 'shader', id: 'pitch-guide', name: 'Pitch Guide' },
  { kind: 'shader', id: 'neon', name: 'Neon' },
  { kind: 'pixabay' },
  { kind: 'source' },
  {
    kind: 'custom',
    background: { id: 'photo-1', name: 'Concert Photo', background_type: 'image' },
  },
  {
    kind: 'custom',
    background: { id: 'clip-1', name: 'Loop Clip', background_type: 'video' },
  },
];

const audioThemes = baseThemes.filter((theme) => theme.kind !== 'source');

describe('resolveInitialBackgroundKey', () => {
  it('defaults to original video (source) when song.is_video is true and custom_background_id is null even if config.last_background is set', () => {
    const key = resolveInitialBackgroundKey({
      themes: baseThemes,
      config: {
        last_background: { kind: 'custom', id: 'photo-1' },
        last_theme: 0,
      },
      song: {
        is_video: true,
        custom_background_id: null,
      },
    });
    assert.equal(key, 'source');

    const keyWithShaderConfig = resolveInitialBackgroundKey({
      themes: baseThemes,
      config: {
        last_background: { kind: 'built_in_shader', id: 'neon' },
        last_theme: 2,
      },
      song: {
        is_video: true,
        custom_background_id: undefined,
      },
    });
    assert.equal(keyWithShaderConfig, 'source');
  });

  it('uses explicit song.custom_background_id to override original video', () => {
    const key = resolveInitialBackgroundKey({
      themes: baseThemes,
      config: {
        last_background: { kind: 'built_in_shader', id: 'aurora' },
        last_theme: 0,
      },
      song: {
        is_video: true,
        custom_background_id: 'photo-1',
      },
    });
    assert.equal(key, 'custom:photo-1');
  });

  it('returns to source when custom_background_id is reverted to null', () => {
    const beforeRevert = resolveInitialBackgroundKey({
      themes: baseThemes,
      config: { last_background: { kind: 'custom', id: 'photo-1' }, last_theme: 0 },
      song: { is_video: true, custom_background_id: 'photo-1' },
    });
    assert.equal(beforeRevert, 'custom:photo-1');

    const afterRevert = resolveInitialBackgroundKey({
      themes: baseThemes,
      config: { last_background: { kind: 'custom', id: 'photo-1' }, last_theme: 0 },
      song: { is_video: true, custom_background_id: null },
    });
    assert.equal(afterRevert, 'source');
  });

  it('falls back to source for video songs when custom_background_id is missing or deleted', () => {
    const key = resolveInitialBackgroundKey({
      themes: baseThemes,
      config: { last_background: { kind: 'built_in_shader', id: 'neon' }, last_theme: 0 },
      song: { is_video: true, custom_background_id: 'deleted-photo-999' },
    });
    assert.equal(key, 'source');
  });

  it('falls back to global config or first shader for audio songs when custom_background_id is missing or deleted', () => {
    const withGlobalConfig = resolveInitialBackgroundKey({
      themes: audioThemes,
      config: { last_background: { kind: 'built_in_shader', id: 'neon' }, last_theme: 0 },
      song: { is_video: false, custom_background_id: 'deleted-photo-999' },
    });
    assert.equal(withGlobalConfig, 'shader:neon');

    const withNoConfig = resolveInitialBackgroundKey({
      themes: audioThemes,
      config: { last_background: null, last_theme: null },
      song: { is_video: false, custom_background_id: 'deleted-photo-999' },
    });
    assert.equal(withNoConfig, 'shader:aurora');
  });
});

describe('resolveErrorFallbackKind', () => {
  it('falls back to source when a custom background fails on a video song', () => {
    assert.equal(
      resolveErrorFallbackKind({ failedThemeKind: 'custom', hasSourceVideo: true }),
      'source',
    );
  });

  it('falls back to shader when a custom background fails on an audio-only song', () => {
    assert.equal(
      resolveErrorFallbackKind({ failedThemeKind: 'custom', hasSourceVideo: false }),
      'shader',
    );
  });

  it('falls back to shader when the source video itself or another theme fails', () => {
    assert.equal(
      resolveErrorFallbackKind({ failedThemeKind: 'source', hasSourceVideo: true }),
      'shader',
    );
    assert.equal(
      resolveErrorFallbackKind({ failedThemeKind: 'pixabay', hasSourceVideo: true }),
      'shader',
    );
  });
});

describe('describeBackgroundSource', () => {
  it('describes original video and custom overrides accurately', () => {
    assert.deepEqual(describeBackgroundSource({ kind: 'source' }, { is_video: true }), {
      kind: 'original_video',
      isOverridingOriginalVideo: false,
    });

    assert.deepEqual(
      describeBackgroundSource(
        {
          kind: 'custom',
          background: { id: 'photo-1', name: 'Concert Photo', background_type: 'image' },
        },
        { is_video: true },
      ),
      {
        kind: 'custom_image',
        label: 'Concert Photo',
        isOverridingOriginalVideo: true,
      },
    );

    assert.deepEqual(
      describeBackgroundSource(
        {
          kind: 'custom',
          background: { id: 'clip-1', name: 'Loop Clip', background_type: 'video' },
        },
        { is_video: false },
      ),
      {
        kind: 'custom_video',
        label: 'Loop Clip',
        isOverridingOriginalVideo: false,
      },
    );
  });
});
