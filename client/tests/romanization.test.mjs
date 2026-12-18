import test from 'node:test';
import assert from 'node:assert/strict';
import { romanizationEnabled } from '../src/features/playback/utils/romanization.ts';

test('only Japanese is on by default, even with the legacy global setting', () => {
  for (const lang of ['ja', 'ja-JP', 'Japanese']) assert.equal(romanizationEnabled(lang, {}), true);
  for (const lang of ['zh', 'zh-TW', 'yue', 'ko', 'en', 'unknown']) {
    assert.equal(romanizationEnabled(lang, { lyrics_romanization_mode: 'enabled' }), false);
  }
});

test('each language setting is independent', () => {
  const settings = { lyrics_romanize_ja: false, lyrics_romanize_zh: true, lyrics_romanize_ko: true };
  assert.equal(romanizationEnabled('ja', settings), false);
  assert.equal(romanizationEnabled('zh-Hant', settings), true);
  assert.equal(romanizationEnabled('yue', settings), false);
  assert.equal(romanizationEnabled('ko', settings), true);
});
