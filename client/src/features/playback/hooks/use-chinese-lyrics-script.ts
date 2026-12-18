import { useSharedAdminSettings } from '@/shared/config/use-shared-admin-settings';
import type { ChineseLyricsScript } from '@/types/ChineseLyricsScript';

export const CHINESE_SCRIPTS = ['original', 'traditional', 'simplified'] as const satisfies readonly ChineseLyricsScript[];

export function isChineseLyricsScript(value: unknown): value is ChineseLyricsScript {
  return value === 'original' || value === 'traditional' || value === 'simplified';
}

export function useChineseLyricsScript() {
  const { data, patch, disabled } = useSharedAdminSettings();
  const raw = data?.lyrics_chinese_script;
  const script: ChineseLyricsScript = isChineseLyricsScript(raw) ? raw : 'traditional';
  return { script, setScript: (value: ChineseLyricsScript) => patch({ lyrics_chinese_script: value }), disabled };
}
