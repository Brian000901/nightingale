import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect } from 'react';

import { getPreloadedConfig, loadConfig } from '@/bridge/config';
import { listen } from '@/bridge/runtime';
import { CONFIG } from '@/shared/query-keys';

export const useConfig = (enabled = true) => {
  const preloaded = getPreloadedConfig();
  const queryClient = useQueryClient();

  useEffect(() => {
    if (!enabled) {
      return undefined;
    }
    let cancelled = false;
    const stops: (() => void)[] = [];
    for (const event of ['remote-background-selected', 'remote-admin-settings-changed']) {
      void listen(event, () => {
        void queryClient.invalidateQueries({ queryKey: CONFIG });
      }).then((unlisten) => {
        if (cancelled) unlisten();
        else stops.push(unlisten);
      });
    }
    return () => {
      cancelled = true;
      for (const stop of stops) stop();
    };
  }, [enabled, queryClient]);

  return useQuery({
    queryKey: CONFIG,
    queryFn: loadConfig,
    enabled,
    ...(preloaded !== undefined ? { initialData: preloaded } : {}),
  });
};

