import { useSharedAdminSettings } from '@/shared/config/use-shared-admin-settings';
import type { BackgroundFit } from '@/types/BackgroundFit';

export const BACKGROUND_FITS = ['contain', 'cover', 'fill'] as const satisfies readonly BackgroundFit[];

export function isBackgroundFit(value: unknown): value is BackgroundFit {
  return value === 'contain' || value === 'cover' || value === 'fill';
}

/** The host and every authenticated admin share the same persisted setting. */
export function useBackgroundFit() {
  const { data, patch, disabled } = useSharedAdminSettings();
  const rawFit = data?.background_fit;
  const fit: BackgroundFit = isBackgroundFit(rawFit) ? rawFit : 'cover';
  return { fit, setFit: (value: BackgroundFit) => patch({ background_fit: value }), disabled };
}
