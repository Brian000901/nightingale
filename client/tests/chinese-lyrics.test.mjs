import assert from 'node:assert/strict';
import { test } from 'node:test';
import { convertChineseLyrics } from '../src/features/playback/utils/chinese-lyrics.ts';

const lines = [{
  text: '头发和臺灣', start: 1, end: 4,
  words: [
    { word: '头', start: 1, end: 2, reading: 'tou', score: 0.8 },
    { word: '发', start: 2, end: 2.5, reading: 'fa', estimated: true },
    { word: '和臺灣', start: 2.5, end: 4 },
  ],
}];

test('Chinese display conversion uses phrase context while preserving timed tokens', () => {
  const result = convertChineseLyrics(lines, 'zh', 'traditional');
  assert.equal(result[0].text, '頭髮和臺灣');
  assert.deepEqual(result[0].words.map((w) => w.word), ['頭', '髮', '和臺灣']);
  for (let i = 0; i < lines[0].words.length; i++) {
    const { word: _original, ...timing } = lines[0].words[i];
    const { word: _converted, ...actual } = result[0].words[i];
    assert.deepEqual(actual, timing);
  }
  assert.deepEqual([result[0].start, result[0].end], [1, 4]);
  assert.equal(lines[0].words[0].word, '头');
});

test('simplified display, original mode and non-Chinese languages', () => {
  const result = convertChineseLyrics(lines, 'zh-TW', 'simplified');
  assert.equal(result[0].text, '头发和台湾');
  assert.equal(convertChineseLyrics(lines, 'zh', 'original'), lines);
  assert.equal(convertChineseLyrics(lines, 'ja', 'traditional'), lines);
  assert.equal(convertChineseLyrics(lines, 'en', 'simplified'), lines);
  assert.equal(convertChineseLyrics(lines, 'unknown', 'traditional'), lines);
  assert.equal(convertChineseLyrics(lines, 'yue', 'traditional')[0].words[1].word, '髮');
});

test('multilingual subtitles convert Chinese runs without changing Japanese or English', () => {
  const mixed = [{
    text: '头发  日本の国 English 臺灣', start: 1, end: 7,
    words: [
      { word: '头', start: 1, end: 2, language: 'zh', reading: 'tóu' },
      { word: '发', start: 2, end: 3, language: 'zh', estimated: true },
      { word: '日本の国', start: 3, end: 4, language: 'ja' },
      { word: 'English', start: 4, end: 5 },
      { word: '臺灣', start: 5, end: 7, language: 'yue' },
    ],
  }];
  const result = convertChineseLyrics(mixed, 'mul', 'traditional');
  assert.equal(result[0].text, '頭髮  日本の国 English 臺灣');
  assert.deepEqual(result[0].words.map(({ word }) => word), ['頭', '髮', '日本の国', 'English', '臺灣']);
  assert.deepEqual(result[0].words.map(({ word: _, ...metadata }) => metadata),
    mixed[0].words.map(({ word: _, ...metadata }) => metadata));
  assert.equal(convertChineseLyrics(mixed, 'mul', 'simplified')[0].text, '头发  日本の国 English 台湾');
  assert.equal(convertChineseLyrics(mixed, 'mul', 'original'), mixed);
  assert.equal(mixed[0].words[0].word, '头');
});
