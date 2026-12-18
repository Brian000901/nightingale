import { useId } from 'react';

import { BACKGROUND_FITS, isBackgroundFit, useBackgroundFit } from '@/features/playback/hooks/use-background-fit';
import { useTranslation, type TranslationKey } from '@/i18n';
import { Label } from '@/shared/components/ui/label';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/shared/components/ui/select';
import type { BackgroundFit } from '@/types/BackgroundFit';

const LABELS: Record<BackgroundFit, TranslationKey> = {
  contain: 'playback.background.fitContain',
  cover: 'playback.background.fitCover',
  fill: 'playback.background.fitFill',
};

export function BackgroundFitSelect({
  showLabel = true,
  className = 'w-full min-w-0 text-sm data-[size=default]:h-11',
  size,
}: {
  showLabel?: boolean;
  className?: string;
  size?: 'sm' | 'default';
}) {
  const { t } = useTranslation();
  const { fit, setFit, disabled } = useBackgroundFit();
  const id = useId();

  return (
    <div className="grid min-w-0 gap-2">
      {showLabel && <Label htmlFor={id}>{t('playback.background.fit')}</Label>}
      <Select
        value={fit}
        disabled={disabled}
        onValueChange={(value) => {
          if (isBackgroundFit(value)) setFit(value);
        }}
      >
        <SelectTrigger id={id} size={size} className={className} aria-label={t('playback.background.fit')}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {BACKGROUND_FITS.map((mode) => (
            <SelectItem key={mode} value={mode}>
              {t(LABELS[mode])}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  );
}
