import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Trash2Icon } from 'lucide-react';
import prettyBytes from 'pretty-bytes';
import { toast } from 'sonner';

import { parseOnlineImportError } from '@/bridge/online-auth';
import { invoke } from '@/bridge/runtime';
import { useTranslation, t } from '@/i18n';
import { Button } from '@/shared/components/ui/button';
import { Progress } from '@/shared/components/ui/progress';
import { ONLINE_REQUESTS } from './online-search';

type OnlineRequest = {
  id: string;
  url: string;
  title: string | null;
  status: 'queued' | 'downloading' | 'waiting_analysis' | 'analyzing' | 'failed';
  canRemove: boolean;
  instrumental?: boolean;
  errorCode?: string | null;
  percent?: number | null;
  downloadedBytes?: number | null;
  totalBytes?: number | null;
  speed?: string | null;
  eta?: string | null;
  message?: string | null;
};

function onlineRequestStatus(request: OnlineRequest): string {
  if (
    request.status === 'failed' &&
    request.errorCode !== undefined &&
    request.errorCode !== null &&
    request.errorCode !== ''
  ) {
    const error = parseOnlineImportError(`[${request.errorCode}]`, null);
    if (error.code !== 'unknown') {
      return t(error.titleKey);
    }
  }
  return t(`remote.onlineQueue.${request.status}`);
}

function formatRequestPercent(percent: number): string {
  const clamped = Math.min(100, Math.max(0, percent));
  return clamped >= 100 ? '100%' : `${clamped.toFixed(1)}%`;
}

function formatRequestDetails(request: OnlineRequest): string {
  const parts: string[] = [];
  const downloaded = request.downloadedBytes ?? null;
  const total = request.totalBytes ?? null;
  if (downloaded !== null && total !== null && total > 0) {
    parts.push(`${prettyBytes(downloaded)} / ${prettyBytes(total)}`);
  } else if (downloaded !== null && downloaded > 0) {
    parts.push(prettyBytes(downloaded));
  }
  if (request.speed !== undefined && request.speed !== null && request.speed !== '') {
    parts.push(request.speed);
  }
  if (request.eta !== undefined && request.eta !== null && request.eta !== '') {
    parts.push(`ETA ${request.eta}`);
  }
  return parts.join(' · ');
}

function getRequestDetailsText(request: OnlineRequest): string {
  if (request.status === 'downloading') {
    return formatRequestDetails(request);
  }
  if (request.status === 'analyzing') {
    return request.message ?? '';
  }
  return '';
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
  if (requests.length === 0) {
    return null;
  }
  return (
    <section className="max-h-[min(30dvh,16rem)] shrink-0 overflow-y-auto rounded-lg border p-3">
      <h2 className="mb-2 text-sm font-medium">{t('remote.onlineQueue.pending')}</h2>
      {requests.map((request) => {
        const showProgress = request.status === 'downloading' || request.status === 'analyzing';
        const percent = request.percent ?? null;
        const details = getRequestDetailsText(request);
        return (
          <div key={request.id} className="flex min-w-0 items-center gap-2 border-t py-2">
            <div className="min-w-0 flex-1">
              <p className="truncate text-sm">{request.title ?? request.url}</p>
              <div className="flex items-center justify-between gap-2 text-xs text-muted-foreground">
                <span className="truncate">
                  {onlineRequestStatus(request)}
                  {request.instrumental === true ? ` · ${t('onlineSearch.instrumental')}` : ''}
                </span>
                {showProgress && percent !== null && (
                  <span className="shrink-0 tabular-nums">{formatRequestPercent(percent)}</span>
                )}
              </div>
              {showProgress && <Progress value={percent} className="mt-1.5 h-1.5" />}
              {details !== '' && (
                <p className="mt-1 truncate text-[11px] tabular-nums text-muted-foreground">{details}</p>
              )}
            </div>
            {request.canRemove && (
              <Button
                variant="ghost"
                size="icon"
                disabled={remove.isLoading}
                aria-label={t('common.actions.remove')}
                onClick={() => remove.mutate(request.id)}
              >
                <Trash2Icon />
              </Button>
            )}
          </div>
        );
      })}
    </section>
  );
}
