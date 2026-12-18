import { useQuery } from '@tanstack/react-query';
import { Loader2Icon } from 'lucide-react';
import prettyBytes from 'pretty-bytes';

import { invoke } from '@/bridge/runtime';
import { useTranslation } from '@/i18n';
import { Progress } from '@/shared/components/ui/progress';

type ModelDownloadProgress = {
  model: string;
  file_name: string;
  downloaded_bytes: number;
  total_bytes: number | null;
  phase: 'connecting' | 'downloading' | 'verifying';
};

/** Poll the snapshot so clients joining halfway through a download see it too. */
export const ModelDownloadIndicator = () => {
  const { t } = useTranslation();
  const { data, isError } = useQuery({
    queryKey: ['model-download-progress'],
    queryFn: () => invoke<ModelDownloadProgress | null>('load_model_download_progress'),
    refetchInterval: (progress) => (progress ? 1000 : 2000),
    retry: false,
  });

  const { data: analysis } = useQuery({
    queryKey: ['room-analysis-progress'],
    queryFn: () => invoke<{ title: string | null; percent: number } | null>('load_room_analysis_progress'),
    refetchInterval: 2000,
    retry: false,
  });
  if (!data || isError) {
    if (!analysis) return null;
    return (
      <div role="status" aria-live="polite" className="pointer-events-none fixed right-4 bottom-[max(1rem,env(safe-area-inset-bottom))] z-50 flex w-72 max-w-[calc(100vw-2rem)] flex-col gap-1.5 rounded-lg border bg-popover/95 p-3 text-popover-foreground shadow-lg backdrop-blur">
        <div className="flex items-center gap-1.5 text-xs font-medium">
          <Loader2Icon className="size-3.5 animate-spin text-primary" aria-hidden="true" />
          {t('library.songStatus.analyzing', { progress: Math.round(analysis.percent) })}
        </div>
        {analysis.title && <div className="truncate text-xs">{analysis.title}</div>}
        <Progress value={analysis.percent} className="h-1.5" />
      </div>
    );
  }

  const total = data.total_bytes;
  const percent = total !== null && total > 0
    ? Math.min(100, Math.floor((data.downloaded_bytes / total) * 100))
    : null;
  const bytes = total !== null && total > 0
    ? `${prettyBytes(data.downloaded_bytes)} / ${prettyBytes(total)}`
    : data.downloaded_bytes > 0
      ? prettyBytes(data.downloaded_bytes)
      : null;
  const label =
    data.phase === 'connecting'
      ? t('analysis.modelDownload.connecting')
      : data.phase === 'verifying'
        ? t('analysis.modelDownload.verifying')
        : t('analysis.modelDownload.downloading');

  return (
    <div
      role="status"
      aria-live="polite"
      className="pointer-events-none fixed right-4 bottom-[max(1rem,env(safe-area-inset-bottom))] z-50 flex w-72 max-w-[calc(100vw-2rem)] flex-col gap-1.5 rounded-lg border bg-popover/95 p-3 text-popover-foreground shadow-lg backdrop-blur"
    >
      <div className="flex items-center justify-between gap-2 text-xs font-medium">
        <span className="flex min-w-0 items-center gap-1.5">
          <Loader2Icon className="size-3.5 shrink-0 animate-spin text-primary" aria-hidden="true" />
          <span>{label}</span>
        </span>
        {percent !== null && <span className="shrink-0 font-mono">{percent}%</span>}
      </div>
      <div className="truncate text-xs font-medium">{data.model}</div>
      <div className="truncate text-[11px] text-muted-foreground" title={data.file_name}>
        {data.file_name}
      </div>
      {percent !== null && <Progress value={percent} className="h-1.5" />}
      {bytes && <div className="text-[11px] text-muted-foreground">{bytes}</div>}
      {analysis && <div className="truncate text-[11px] text-muted-foreground">{t('library.songStatus.analyzing', { progress: Math.round(analysis.percent) })}{analysis.title ? ` · ${analysis.title}` : ''}</div>}
    </div>
  );
};
