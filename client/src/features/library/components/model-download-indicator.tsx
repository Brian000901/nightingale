import { useQuery } from '@tanstack/react-query';
import { Loader2Icon, MinusIcon, Maximize2Icon } from 'lucide-react';
import { useState } from 'react';
import { useLocation } from 'react-router';
import prettyBytes from 'pretty-bytes';

import { invoke } from '@/bridge/runtime';
import { useTranslation } from '@/i18n';
import { analysisStageLabel } from '@/features/library/lib/analysis-stage';
import { Progress } from '@/shared/components/ui/progress';
import type { AnalysisLive } from '@/types/AnalysisLive';

type ModelDownloadProgress = {
  model: string;
  file_name: string;
  downloaded_bytes: number;
  total_bytes: number | null;
  phase: 'connecting' | 'downloading' | 'verifying';
};

/** Host-only floating status. Remote clients show their inline queue status. */
export const ModelDownloadIndicator = () => {
  const { t } = useTranslation();
  const { pathname } = useLocation();
  const playback = pathname.replace(/\/+$/, '') === '/playback';
  const [minimized, setMinimized] = useState(false);
  const { data, isError } = useQuery({
    queryKey: ['model-download-progress'],
    enabled: !playback,
    queryFn: () => invoke<ModelDownloadProgress | null>('load_model_download_progress'),
    refetchInterval: (progress) => (progress ? 1000 : 2000),
    retry: false,
  });

  const { data: analysis } = useQuery({
    queryKey: ['room-analysis-progress'],
    enabled: !playback,
    queryFn: () => invoke<{ title: string | null; percent: number; live?: AnalysisLive | null } | null>('load_room_analysis_progress'),
    refetchInterval: 2000,
    retry: false,
  });
  const model = isError ? null : data;
  if (playback || (!model && !analysis)) return null;

  const toggleLabel = t(minimized ? 'analysis.modelDownload.expand' : 'analysis.modelDownload.minimize');
  const panelPosition = 'fixed right-4 bottom-[max(1rem,env(safe-area-inset-bottom))] z-50';
  const toggle = (
    <button
      type="button"
      className="pointer-events-auto flex size-7 shrink-0 items-center justify-center rounded hover:bg-muted focus-visible:ring-2 focus-visible:ring-primary"
      onClick={() => setMinimized((value) => !value)}
      aria-label={toggleLabel}
      title={toggleLabel}
      aria-expanded={!minimized}
    >
      {minimized ? <Maximize2Icon className="size-3.5" /> : <MinusIcon className="size-3.5" />}
    </button>
  );

  if (minimized) {
    return (
      <div className={`${panelPosition} rounded-lg border bg-popover/95 p-0.5 text-popover-foreground shadow-lg`}>
        {toggle}
      </div>
    );
  }

  if (!model) {
    return (
      <div role="status" aria-live="polite" className={`pointer-events-none ${panelPosition} flex w-72 max-w-[calc(100vw-2rem)] flex-col gap-1.5 rounded-lg border bg-popover/95 p-3 text-popover-foreground shadow-lg backdrop-blur`}>
        <div className="flex items-center justify-between gap-1.5 text-xs font-medium">
          <span className="flex min-w-0 items-center gap-1.5">
            <Loader2Icon className="size-3.5 shrink-0 animate-spin text-primary" aria-hidden="true" />
            {analysisStageLabel(analysis?.percent, analysis?.live)}
          </span>
          {toggle}
        </div>
        {analysis?.title && <div className="truncate text-xs">{analysis.title}</div>}
      </div>
    );
  }

  const total = model.total_bytes;
  const percent = total !== null && total > 0
    ? Math.min(100, Math.floor((model.downloaded_bytes / total) * 100))
    : null;
  const bytes = total !== null && total > 0
    ? `${prettyBytes(model.downloaded_bytes)} / ${prettyBytes(total)}`
    : model.downloaded_bytes > 0
      ? prettyBytes(model.downloaded_bytes)
      : null;
  const label =
    model.phase === 'connecting'
      ? t('analysis.modelDownload.connecting')
      : model.phase === 'verifying'
        ? t('analysis.modelDownload.verifying')
        : t('analysis.modelDownload.downloading');

  return (
    <div
      role="status"
      aria-live="polite"
      className={`pointer-events-none ${panelPosition} flex w-72 max-w-[calc(100vw-2rem)] flex-col gap-1.5 rounded-lg border bg-popover/95 p-3 text-popover-foreground shadow-lg backdrop-blur`}
    >
      <div className="flex items-center justify-between gap-2 text-xs font-medium">
        <span className="flex min-w-0 items-center gap-1.5">
          <Loader2Icon className="size-3.5 shrink-0 animate-spin text-primary" aria-hidden="true" />
          <span>{label}</span>
        </span>
        <span className="flex shrink-0 items-center gap-1">
          {percent !== null && <span className="font-mono">{percent}%</span>}
          {toggle}
        </span>
      </div>
      <div className="truncate text-xs font-medium">{model.model}</div>
      <div className="truncate text-[11px] text-muted-foreground" title={model.file_name}>
        {model.file_name}
      </div>
      {(percent !== null || model.phase === "downloading") && <Progress value={percent} className="h-1.5" />}
      {bytes && <div className="text-[11px] text-muted-foreground">{bytes}</div>}
      {analysis && <div className="truncate text-[11px] text-muted-foreground">{analysisStageLabel(analysis.percent, analysis.live)}{analysis.title ? ` · ${analysis.title}` : ''}</div>}
    </div>
  );
};
