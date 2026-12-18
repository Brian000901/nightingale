import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect } from 'react';
import { toast } from 'sonner';

import { invoke, listen } from '@/bridge/runtime';
import { t } from '@/i18n';

type AdminSettings = Record<string, string | number | boolean>;
const SETTINGS = ['remote-admin-settings'];

/** Persist individual shared settings, without overwriting other devices' changes. */
export function useSharedAdminSettings() {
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
    mutationFn: (patch: AdminSettings) =>
      invoke<AdminSettings>('patch_remote_admin_settings', { patch }),
    onSuccess: (settings) => {
      client.setQueryData(SETTINGS, settings);
      void client.invalidateQueries({ queryKey: SETTINGS });
    },
    onError: (error: Error) => toast.error(
      t('shared.config.useConfigMutation.errorUpdatingTheLocalConfig', { value1: error.message }),
    ),
  });
  return { data, patch: mutation.mutate, disabled: data === undefined || mutation.isLoading };
}
