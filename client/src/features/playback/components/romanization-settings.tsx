import { ROMANIZATION_DEFAULTS, ROMANIZATION_LANGUAGES } from '@/features/playback/utils/romanization';
import { useTranslation } from '@/i18n';
import { Button } from '@/shared/components/ui/button';
import { useSharedAdminSettings } from '@/shared/config/use-shared-admin-settings';

export function RomanizationSettings({ focusClassName }: {
  focusClassName?: (slot: number) => string | undefined;
}) {
  const { t } = useTranslation();
  const { data, patch, disabled } = useSharedAdminSettings();
  return (
    <div className="grid grid-cols-2 gap-2">
      {ROMANIZATION_LANGUAGES.map(({ key, label }, i) => {
        const stored = data?.[key];
        const enabled = typeof stored === 'boolean' ? stored : ROMANIZATION_DEFAULTS[key];
        return <Button key={key} type="button" aria-pressed={enabled} variant={enabled ? 'default' : 'outline'}
          disabled={disabled} className={focusClassName?.(i)}
          onClick={() => patch({ [key]: !enabled })}>
          {t(label)}
        </Button>;
      })}
    </div>
  );
}
