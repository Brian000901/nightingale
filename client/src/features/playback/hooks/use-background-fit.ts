import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect } from 'react';
import { toast } from 'sonner';

import { invoke, listen } from '@/bridge/runtime';
import { t } from '@/i18n';
import type { BackgroundFit } from '@/types/BackgroundFit';

type AdminSettings = Record<string, string | number | boolean>;
const SETTINGS = ['remote-admin-settings'];

export const BACKGROUND_FITS = ['contain', 'cover', 'fill'] as const satisfies readonly BackgroundFit[];

export function isBackgroundFit(value: unknown): value is BackgroundFit {
  return value === 'contain' || value === 'cover' || value === 'fill';
}

/** The host and every authenticated admin share the same persisted setting. */
export function useBackgroundFit() {
  const client = useQueryClient();
  const { data } = useQuery({
    queryKey: SETTINGS,
    queryFn: () => invoke<AdminSettings>('load_remote_admin_settings'),
    refetchInterval: 4000,
    refetchIntervalInBackground: true,
    retry: false,
  });

  useEffect(() => {
    let disposed = false;
    let stop: (() => void) | undefined;
    void listen('remote-admin-settings-changed', () => {
      void client.invalidateQueries({ queryKey: SETTINGS });
    }).then((unlisten) => {
      if (disposed) unlisten();
      else {
        stop = unlisten;
        void client.invalidateQueries({ queryKey: SETTINGS });
      }
    }).catch(() => undefined);
    return () => {
      disposed = true;
      stop?.();
    };
  }, [client]);

  const mutation = useMutation({
    mutationFn: (fit: BackgroundFit) =>
      invoke<AdminSettings>('patch_remote_admin_settings', { patch: { background_fit: fit } }),
    onSuccess: (settings) => {
      client.setQueryData(SETTINGS, settings);
      void client.invalidateQueries({ queryKey: SETTINGS });
    },
    onError: (error: Error) => toast.error(
      t('shared.config.useConfigMutation.errorUpdatingTheLocalConfig', { value1: error.message }),
    ),
  });

  const rawFit = data?.background_fit;
  const fit: BackgroundFit = isBackgroundFit(rawFit) ? rawFit : 'cover';
  return {
    fit,
    setFit: mutation.mutate,
    disabled: data === undefined || mutation.isLoading,
  };
}
