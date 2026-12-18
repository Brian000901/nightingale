export const ROMANIZATION_DEFAULTS = {
  lyrics_romanize_ja: true,
  lyrics_romanize_zh: false,
  lyrics_romanize_yue: false,
  lyrics_romanize_ko: false,
} as const;

export type RomanizationKey = keyof typeof ROMANIZATION_DEFAULTS;

export const ROMANIZATION_LANGUAGES = [
  { key: 'lyrics_romanize_ja', label: 'languages.japanese' },
  { key: 'lyrics_romanize_zh', label: 'languages.mandarin' },
  { key: 'lyrics_romanize_yue', label: 'languages.cantonese' },
  { key: 'lyrics_romanize_ko', label: 'languages.korean' },
] as const;

export function romanizationEnabled(
  language: string,
  settings: Partial<Record<RomanizationKey, unknown>> | null | undefined,
): boolean {
  const normalized = language.toLowerCase().replaceAll('_', '-');
  const lang = normalized.split('-')[0];
  const key: RomanizationKey | undefined =
    ['ja', 'jpn', 'japanese'].includes(lang) ? 'lyrics_romanize_ja'
    : ['yue', 'cantonese'].includes(lang) ? 'lyrics_romanize_yue'
    : ['zh', 'cmn', 'chinese', 'mandarin'].includes(lang) ? 'lyrics_romanize_zh'
    : ['ko', 'kor', 'korean'].includes(lang) ? 'lyrics_romanize_ko'
    : undefined;
  if (!key) return false;
  const value = settings?.[key];
  return typeof value === 'boolean' ? value : ROMANIZATION_DEFAULTS[key];
}
