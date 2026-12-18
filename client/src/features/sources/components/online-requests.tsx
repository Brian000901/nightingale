import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Trash2Icon } from 'lucide-react';
import { toast } from 'sonner';

import { parseOnlineImportError } from '@/bridge/online-auth';
import { invoke } from '@/bridge/runtime';
import { useTranslation, t } from '@/i18n';
import { Button } from '@/shared/components/ui/button';
import { Progress } from '@/shared/components/ui/progress';
import { ONLINE_REQUESTS } from './online-search';

type OnlineRequest = { id: string; url: string; title: string | null; status: 'queued' | 'downloading' | 'waiting_analysis' | 'analyzing' | 'failed'; canRemove: boolean; instrumental?: boolean; errorCode?: string | null; analysisProgress?: number | null };
function onlineRequestStatus(request: OnlineRequest): string {
  if (request.status === 'analyzing' && typeof request.analysisProgress === 'number') {
    return t('library.songStatus.analyzing', { progress: Math.round(request.analysisProgress) });
  }
  if (request.status === 'failed' && request.errorCode) {
    const error = parseOnlineImportError(`[${request.errorCode}]`, null);
    if (error.code !== 'unknown') return t(error.titleKey);
  }
  return t(`remote.onlineQueue.${request.status}`);
}

export function OnlineRequests() {
  useTranslation();
  const client = useQueryClient();
  const { data: requests = [] } = useQuery({
    queryKey: ONLINE_REQUESTS,
    queryFn: () => invoke<OnlineRequest[]>('load_online_queue_requests'),
    refetchInterval: 2000,
  });
  const remove = useMutation({
    mutationFn: (id: string) => invoke('remove_online_queue_request', { id }),
    onSuccess: () => void client.invalidateQueries({ queryKey: ONLINE_REQUESTS }),
    onError: (error: Error) => toast.error(error.message),
  });
  if (requests.length === 0) return null;
  return (
    <section className="max-h-[min(30dvh,16rem)] shrink-0 overflow-y-auto rounded-lg border p-3">
      <h2 className="mb-2 text-sm font-medium">{t('remote.onlineQueue.pending')}</h2>
      {requests.map((request) => (
        <div key={request.id} className="flex min-w-0 items-center gap-2 border-t py-2">
          <div className="min-w-0 flex-1">
            <p className="truncate text-sm">{request.title ?? request.url}</p>
            <p className="text-xs text-muted-foreground">{onlineRequestStatus(request)}{request.instrumental ? ` · ${t('onlineSearch.instrumental')}` : ''}</p>
            {request.status === 'analyzing' && typeof request.analysisProgress === 'number' && (
              <Progress value={request.analysisProgress} className="mt-1.5 h-1" />
            )}
          </div>
          {request.canRemove && <Button variant="ghost" size="icon" disabled={remove.isLoading} aria-label={t('common.actions.remove')} onClick={() => remove.mutate(request.id)}><Trash2Icon /></Button>}
        </div>
      ))}
    </section>
  );
}

