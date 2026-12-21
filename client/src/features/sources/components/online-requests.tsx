import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Loader2Icon, Trash2Icon } from 'lucide-react';
import { toast } from 'sonner';

import { parseOnlineImportError } from '@/bridge/online-auth';
import { invoke } from '@/bridge/runtime';
import { useTranslation, t } from '@/i18n';
import { Button } from '@/shared/components/ui/button';
import { analysisStageLabel } from '@/features/library/lib/analysis-stage';
import { ONLINE_REQUESTS } from '@/shared/query-keys';
import { OnlineDownloadProgress } from './online-download-progress';
import type { OnlineImportProgress } from '@/types/OnlineImportProgress';
import type { AnalysisLive } from '@/types/AnalysisLive';

type OnlineRequest = { id: string; url: string; title: string | null; status: 'queued' | 'downloading' | 'waiting_analysis' | 'analyzing' | 'failed'; canRemove: boolean; instrumental?: boolean; errorCode?: string | null; analysisProgress?: number | null; analysisLive?: AnalysisLive | null; downloadProgress?: OnlineImportProgress | null };
function onlineRequestStatus(request: OnlineRequest): string {
  if (request.status === 'analyzing') {
    return analysisStageLabel(request.analysisProgress, request.analysisLive);
  }
  if (request.status === 'failed' && request.errorCode) {
    if (request.errorCode === 'analysis_failed') return t('analysis.details.failed');
    if (request.errorCode === 'analysis_cancelled') return t('analysis.details.cancelled');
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
    refetchInterval: 1000,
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
            {request.status === 'downloading' ? (
              <OnlineDownloadProgress progress={request.downloadProgress} />
            ) : <p className="flex items-center gap-1 text-xs text-muted-foreground">
              {request.status === 'analyzing' && <Loader2Icon className="size-3 shrink-0 animate-spin" aria-hidden="true" />}
              {onlineRequestStatus(request)}{request.instrumental ? ` · ${t('onlineSearch.instrumental')}` : ''}
            </p>}
            {request.status === 'downloading' && request.instrumental && <p className="text-xs text-muted-foreground">{t('onlineSearch.instrumental')}</p>}
          </div>
          {request.canRemove && <Button variant="ghost" size="icon" disabled={remove.isLoading} aria-label={t('common.actions.remove')} onClick={() => remove.mutate(request.id)}><Trash2Icon /></Button>}
        </div>
      ))}
    </section>
  );
}

