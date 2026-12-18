import { useId } from 'react';

import { CHINESE_SCRIPTS, isChineseLyricsScript, useChineseLyricsScript } from '@/features/playback/hooks/use-chinese-lyrics-script';
import { useTranslation, type TranslationKey } from '@/i18n';
import { Label } from '@/shared/components/ui/label';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/shared/components/ui/select';
import type { ChineseLyricsScript } from '@/types/ChineseLyricsScript';

const LABELS: Record<ChineseLyricsScript, TranslationKey> = {
  original: 'settings.chineseLyricsOriginal',
  traditional: 'settings.chineseLyricsTraditional',
  simplified: 'settings.chineseLyricsSimplified',
};

export function ChineseLyricsScriptSelect({
  showLabel = true,
  className = 'w-full min-w-0 text-sm data-[size=default]:h-11',
  size,
}: {
  showLabel?: boolean;
  className?: string;
  size?: 'sm' | 'default';
}) {
  const { t } = useTranslation();
  const { script, setScript, disabled } = useChineseLyricsScript();
  const id = useId();
  return (
    <div className="grid min-w-0 gap-2">
      {showLabel && <Label htmlFor={id}>{t('settings.chineseLyricsScript')}</Label>}
      <Select value={script} disabled={disabled} onValueChange={(value) => {
        if (isChineseLyricsScript(value)) setScript(value);
      }}>
        <SelectTrigger id={id} size={size} className={className} aria-label={t('settings.chineseLyricsScript')}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {CHINESE_SCRIPTS.map((mode) => <SelectItem key={mode} value={mode}>{t(LABELS[mode])}</SelectItem>)}
        </SelectContent>
      </Select>
    </div>
  );
}
