import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect } from 'react';

import { loadProfiles } from '@/bridge/profile';
import { listen } from '@/bridge/runtime';
import { PROFILES } from '@/shared/query-keys';
import type { ProfileStore } from '@/types/ProfileStore';

export const useProfiles = () => {
  const client = useQueryClient();
  useEffect(() => {
    let disposed = false;
    let stop: (() => void) | undefined;
    void listen('profiles-changed', () => {
      void client.invalidateQueries({ queryKey: PROFILES });
    }).then((unlisten) => {
      if (disposed) unlisten();
      else stop = unlisten;
    }).catch(() => undefined);
    return () => { disposed = true; stop?.(); };
  }, [client]);
  return useQuery<ProfileStore>({
    queryKey: PROFILES,
    queryFn: loadProfiles,
  });
};
