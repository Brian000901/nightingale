import { Converter } from 'opencc-js';
import type { ChineseLyricsScript } from '@/types/ChineseLyricsScript';
import type { Segment } from '@/types/Transcript';

type Convert = (text: string) => string;
let traditional: Convert | undefined;
let simplified: Convert | undefined;

function chineseLanguage(language: string): boolean {
  // Do not touch Japanese kanji or infer a language from Han characters.
  return /^(zh|cmn|yue|zho|chi)([-_]|$)/i.test(language.trim());
}

function convertSegment(segment: Segment, convert: Convert): Segment {
  const words = segment.words;
  // Convert consecutive CJK tokens together so contextual phrases such as
  // head/hair stay correct even when individual characters have separate times.
  // Only redistribute a phrase when its code-point count is unchanged.
  const source = words.map((word) => word.word).join('');
  const converted = Array.from(convert(source));
  const originalLength = Array.from(source).length;
  let offset = 0;
  const output = words.map((word) => {
    const length = Array.from(word.word).length;
    const text = converted.length === originalLength
      ? converted.slice(offset, offset + length).join('')
      : convert(word.word);
    offset += length;
    return { ...word, word: text };
  });
  return { ...segment, text: convert(segment.text), words: output };
}

/** Display-only conversion: preserve timings, scores, readings and cached input. */
export function convertChineseLyrics(
  segments: Segment[],
  language: string,
  script: ChineseLyricsScript,
): Segment[] {
  if (script === 'original' || !chineseLanguage(language)) return segments;
  const convert = script === 'traditional'
    ? (traditional ??= Converter({ from: 'cn', to: 'tw' }))
    : (simplified ??= Converter({ from: 'tw', to: 'cn' }));
  return segments.map((segment) => convertSegment(segment, convert));
}
