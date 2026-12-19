import { Converter } from 'opencc-js';
import type { ChineseLyricsScript } from '@/types/ChineseLyricsScript';
import type { Segment, Word } from '@/types/Transcript';

type Convert = (text: string) => string;
let traditional: Convert | undefined;
let simplified: Convert | undefined;

function chineseLanguage(language: string | undefined): boolean {
  // Do not touch Japanese kanji or infer a language from Han characters.
  return /^(zh|cmn|yue|zho|chi)([-_]|$)/i.test(language?.trim() ?? '');
}

function convertWords(words: Word[], convert: Convert): Word[] {
  // Convert consecutive CJK tokens together so contextual phrases such as
  // head/hair stay correct even when individual characters have separate times.
  // Only redistribute a phrase when its code-point count is unchanged.
  const source = words.map((word) => word.word).join('');
  const converted = Array.from(convert(source));
  const originalLength = Array.from(source).length;
  let offset = 0;
  return words.map((word) => {
    const length = Array.from(word.word).length;
    const text = converted.length === originalLength
      ? converted.slice(offset, offset + length).join('')
      : convert(word.word);
    offset += length;
    return { ...word, word: text };
  });
}

function convertSegment(segment: Segment, convert: Convert): Segment {
  return { ...segment, text: convert(segment.text), words: convertWords(segment.words, convert) };
}

function convertMultilingualSegment(segment: Segment, convert: Convert): Segment {
  const words = segment.words.slice();
  let start = 0;
  while (start < words.length) {
    if (!chineseLanguage(words[start].language)) {
      start++;
      continue;
    }
    let end = start + 1;
    while (end < words.length && chineseLanguage(words[end].language)) end++;
    const converted = convertWords(segment.words.slice(start, end), convert);
    for (let index = start; index < end; index++) {
      words[index] = converted[index - start];
    }
    start = end;
  }

  // The original line can contain spaces omitted by the timed tokens. Keep
  // those spaces and replace only words with a verified source position.
  let cursor = 0;
  let text = '';
  for (let index = 0; index < words.length; index++) {
    const original = segment.words[index].word;
    const position = segment.text.indexOf(original, cursor);
    if (position < 0) return { ...segment, words };
    text += segment.text.slice(cursor, position) + words[index].word;
    cursor = position + original.length;
  }
  return { ...segment, text: text + segment.text.slice(cursor), words };
}

/** Display-only conversion: preserve timings, scores, readings and cached input. */
export function convertChineseLyrics(
  segments: Segment[],
  language: string,
  script: ChineseLyricsScript,
): Segment[] {
  const multilingual = language.trim().toLowerCase() === 'mul';
  if (script === 'original' || (!multilingual && !chineseLanguage(language))) return segments;
  const convert = script === 'traditional'
    ? (traditional ??= Converter({ from: 'cn', to: 'tw' }))
    : (simplified ??= Converter({ from: 'tw', to: 'cn' }));
  return segments.map((segment) => multilingual
    ? convertMultilingualSegment(segment, convert)
    : convertSegment(segment, convert));
}
