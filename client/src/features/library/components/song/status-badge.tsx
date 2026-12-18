import { useQueryClient } from '@tanstack/react-query';
import {
  ActivityIcon,
  CheckIcon,
  ChevronDownIcon,
  CopyIcon,
  LoaderCircleIcon,
  RotateCcwIcon,
  SquareIcon,
} from 'lucide-react';
import { useEffect, useState } from 'react';
import { toast } from 'sonner';

import { useAnalysis } from '@/features/library/hooks/use-analysis';
import {
  computeHeartbeatAgeMs,
  computeLiveElapsedMs,
  formatBytes,
  formatDurationSeconds,
  formatElapsedMs,
  formatSpeed,
  resolveProgressDisplay,
} from '@/features/library/lib/analysis-progress';
import { t, type TranslationKey } from '@/i18n';
import { Badge } from '@/shared/components/ui/badge';
import { Button } from '@/shared/components/ui/button';
import {
  Popover,
  PopoverContent,
  PopoverHeader,
  PopoverTitle,
  PopoverTrigger,
} from '@/shared/components/ui/popover';
import { Separator } from '@/shared/components/ui/separator';
import { ANALYSIS_QUEUE } from '@/shared/query-keys';
import { cn } from '@/shared/utils/cn';
import type { AnalysisProgressSnapshot } from '@/types/AnalysisProgressSnapshot';
import type { AnalysisQueue } from '@/types/AnalysisQueue';
import type { QueuedStatus } from '@/types/QueuedStatus';
import type { Song } from '@/types/Song';

import { formatTranscriptSource, getSongStatusInfo } from './song-status';

const COPY_FEEDBACK_MS = 1500;
const CLOCK_TICK_MS = 1000;

const STAGE_TRANSLATION_KEYS: Record<string, TranslationKey> = {
  initializing: 'library.songStatus.stage.initializing',
  separation: 'library.songStatus.stage.separation',
  pitch: 'library.songStatus.stage.pitch',
  lyrics: 'library.songStatus.stage.lyrics',
  alignment: 'library.songStatus.stage.alignment',
  scoring: 'library.songStatus.stage.scoring',
  finalizing: 'library.songStatus.stage.finalizing',
  model: 'library.songStatus.stage.model',
};

const SUBSTAGE_TRANSLATION_KEYS: Record<string, TranslationKey> = {
  downloading: 'library.songStatus.substage.downloading',
  extracting: 'library.songStatus.substage.extracting',
  verifying: 'library.songStatus.substage.verifying',
  loading: 'library.songStatus.substage.loading',
  processing: 'library.songStatus.substage.processing',
};

function localizedStageLabel(
  stage: string | null | undefined,
  fallback?: string | null,
): string | null {
  if (!stage) {
    return fallback ?? null;
  }
  const key = STAGE_TRANSLATION_KEYS[stage];
  return key ? t(key) : (fallback ?? stage);
}

function localizedSubstageLabel(substage: string | null | undefined): string | null {
  if (!substage) {
    return null;
  }
  const key = SUBSTAGE_TRANSLATION_KEYS[substage];
  return key ? t(key) : substage;
}

function buildCompactTooltip(
  progress: AnalysisProgressSnapshot | undefined,
  fallbackLabel: string,
): string {
  if (!progress) {
    return fallbackLabel;
  }
  const parts: string[] = [];
  const stageText = localizedStageLabel(progress.stage, progress.stage_label);
  if (stageText) {
    parts.push(stageText);
  }
  const subText = localizedSubstageLabel(progress.substage);
  if (subText && progress.substage !== 'processing') {
    parts.push(subText);
  }
  if (progress.model_name) {
    parts.push(progress.model_name);
  }
  const speedText = formatSpeed(progress.speed_bps);
  if (speedText) {
    parts.push(speedText);
  }
  const etaText = formatDurationSeconds(progress.eta_seconds);
  if (etaText) {
    parts.push(`ETA ${etaText}`);
  }
  return parts.length > 0 ? parts.join(' · ') : fallbackLabel;
}

function AnalyzingPopoverBody({
  song,
  progress,
  fallbackPct,
  onCancel,
  cancelling,
}: {
  song: Song;
  progress: AnalysisProgressSnapshot | undefined;
  fallbackPct: number | null;
  onCancel: () => void;
  cancelling: boolean;
}) {
  const [nowMs, setNowMs] = useState(() => Date.now());

  useEffect(() => {
    const id = setInterval(() => setNowMs(Date.now()), CLOCK_TICK_MS);
    return () => clearInterval(id);
  }, []);

  const display = resolveProgressDisplay(progress, fallbackPct);
  const stageText =
    localizedStageLabel(progress?.stage, progress?.stage_label) ??
    t('library.songStatus.stage.initializing');
  const substageText = localizedSubstageLabel(progress?.substage);

  const dlText = formatBytes(progress?.downloaded_bytes);
  const totalText = formatBytes(progress?.total_bytes);
  const speedText = formatSpeed(progress?.speed_bps);
  const etaText = formatDurationSeconds(progress?.eta_seconds);
  const elapsedText = formatElapsedMs(computeLiveElapsedMs(progress, nowMs));
  const heartbeatAgeMs = computeHeartbeatAgeMs(progress, nowMs);
  const heartbeatText =
    heartbeatAgeMs === null
      ? null
      : heartbeatAgeMs < 1500
        ? t('library.songStatus.justNow')
        : t('library.songStatus.updatedAgo', {
            time: formatElapsedMs(heartbeatAgeMs) ?? '0s',
          });

  const hasBytes = progress?.downloaded_bytes !== null && progress?.downloaded_bytes !== undefined;
  const hasItems =
    progress?.items_done !== null &&
    progress?.items_done !== undefined &&
    progress?.items_total !== null &&
    progress?.items_total !== undefined &&
    progress.items_total > 0;

  return (
    <>
      <PopoverHeader className="flex-row items-center justify-between gap-2">
        <div className="min-w-0 flex-1">
          <PopoverTitle className="truncate">{stageText}</PopoverTitle>
          {substageText ? (
            <p className="text-[0.7rem] text-muted-foreground">{substageText}</p>
          ) : null}
        </div>
        <span className="shrink-0 font-mono text-xs tabular-nums text-muted-foreground">
          {display.indeterminate
            ? t('library.songStatus.indeterminateShort')
            : display.barPct !== null
              ? `${display.barPct}%`
              : '—'}
        </span>
      </PopoverHeader>

      <div
        className="relative h-2 w-full overflow-hidden rounded-full bg-muted"
        role="progressbar"
        aria-label={stageText}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={display.indeterminate ? undefined : (display.barPct ?? undefined)}
      >
        {display.indeterminate ? (
          <div className="h-full w-2/5 animate-pulse rounded-full bg-primary/80" />
        ) : (
          <div
            className="h-full rounded-full bg-primary transition-[width] duration-200"
            style={{ width: `${display.barPct ?? 0}%` }}
          />
        )}
      </div>

      {progress?.model_name ? (
        <div className="rounded-md bg-muted/60 px-2.5 py-2 text-[0.72rem]">
          <div className="truncate font-medium text-foreground" title={progress.model_name}>
            {progress.model_name}
          </div>
          {hasBytes ? (
            <div className="mt-1 flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 text-[0.68rem] tabular-nums text-muted-foreground">
              <span>
                {dlText ?? '0 B'} / {totalText ?? t('library.songStatus.unknownSize')}
              </span>
              <span>
                {speedText ?? '—'}
                {etaText ? ` · ETA ${etaText}` : ''}
              </span>
            </div>
          ) : null}
        </div>
      ) : null}

      {hasItems ? (
        <div className="flex items-center justify-between text-[0.7rem] tabular-nums text-muted-foreground">
          <span>{t('library.songStatus.stageProgress')}</span>
          <span>
            {progress.items_done} / {progress.items_total}
          </span>
        </div>
      ) : null}

      {progress?.message ? (
        <p className="line-clamp-2 text-[0.7rem] text-muted-foreground">{progress.message}</p>
      ) : null}

      <Separator />

      <div className="flex items-center justify-between gap-2 text-[0.68rem] text-muted-foreground">
        <div className="flex min-w-0 items-center gap-1.5 tabular-nums">
          <ActivityIcon className="size-3 shrink-0 text-emerald-500" />
          <span className="truncate">
            {elapsedText ? t('library.songStatus.elapsed', { time: elapsedText }) : null}
            {elapsedText && heartbeatText ? ' · ' : null}
            {heartbeatText}
          </span>
        </div>
        <Button
          variant="destructive"
          size="sm"
          className="h-6 shrink-0 px-2 text-[0.7rem]"
          disabled={cancelling}
          onClick={onCancel}
          aria-label={t('library.songStatus.cancelForSong', { title: song.title })}
        >
          <SquareIcon className="size-2.5" />
          {cancelling ? t('library.songStatus.cancelling') : t('library.songStatus.cancel')}
        </Button>
      </div>
    </>
  );
}

function FailureLog({
  song,
  message,
  errorStage,
  errorModel,
  onRetry,
  retrying,
}: {
  song: Song;
  message: string;
  errorStage?: string | null;
  errorModel?: string | null;
  onRetry: () => void;
  retrying: boolean;
}) {
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!copied) {
      return undefined;
    }

    const id = setTimeout(() => setCopied(false), COPY_FEEDBACK_MS);
    return () => clearTimeout(id);
  }, [copied]);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(message);
      setCopied(true);
    } catch {
      toast.error(t('library.songStatus.copyFailureLogFailed'));
    }
  };

  const stageLabel = localizedStageLabel(errorStage, errorStage);

  return (
    <>
      <PopoverHeader className="flex-row items-center justify-between gap-2">
        <PopoverTitle>{t('library.songStatus.failureTitle')}</PopoverTitle>
        <div className="flex items-center gap-1">
          <Button
            variant="ghost"
            size="icon-sm"
            onClick={() => void copy()}
            aria-label={t('library.songStatus.copyFailureLog')}
            title={t('library.songStatus.copyFailureLog')}
          >
            {copied ? <CheckIcon /> : <CopyIcon />}
          </Button>
          <Button
            variant="secondary"
            size="sm"
            className="h-6 px-2 text-[0.7rem]"
            disabled={retrying}
            onClick={onRetry}
            aria-label={t('library.songStatus.retryForSong', { title: song.title })}
          >
            <RotateCcwIcon className="size-3" />
            {t('library.songStatus.retry')}
          </Button>
        </div>
      </PopoverHeader>
      {stageLabel || errorModel ? (
        <div className="flex flex-wrap gap-1.5 text-[0.68rem] text-muted-foreground">
          {stageLabel ? (
            <span className="rounded bg-destructive/10 px-1.5 py-0.5 text-destructive">
              {t('library.songStatus.failedStage', { stage: stageLabel })}
            </span>
          ) : null}
          {errorModel ? (
            <span className="truncate rounded bg-muted px-1.5 py-0.5">
              {t('library.songStatus.failedModel', { model: errorModel })}
            </span>
          ) : null}
        </div>
      ) : null}
      <Separator />
      <pre className="max-h-48 overflow-auto rounded-md bg-muted/60 p-2 font-mono text-[0.65rem] leading-relaxed whitespace-pre-wrap break-words select-text">
        {message}
      </pre>
    </>
  );
}

export function StatusBadge({
  song,
  queueStatus,
  progress: progressProp,
}: {
  song: Song;
  queueStatus?: QueuedStatus;
  progress?: AnalysisProgressSnapshot;
}) {
  const queryClient = useQueryClient();
  const { cancelAnalysisOne, retryAnalysisOne } = useAnalysis();
  const [actionBusy, setActionBusy] = useState(false);

  const cachedProgress = queryClient.getQueryData<AnalysisQueue>(ANALYSIS_QUEUE)?.progress?.[
    song.file_hash
  ];
  const progress = progressProp ?? cachedProgress;

  const status = getSongStatusInfo(song.is_analyzed, queueStatus, progress);
  const source =
    status.isReady === true && song.transcript_source !== null
      ? formatTranscriptSource(song.transcript_source)
      : null;
  const className = cn('border-foreground/15', status.className);
  const content = (
    <>
      {status.isAnalyzing === true ? <LoaderCircleIcon className="animate-spin" /> : null}
      {source ?? status.label}
    </>
  );

  const handleCancel = async () => {
    setActionBusy(true);
    try {
      await cancelAnalysisOne(song.file_hash);
    } finally {
      setActionBusy(false);
    }
  };

  const handleRetry = async () => {
    setActionBusy(true);
    try {
      await retryAnalysisOne(song.file_hash);
    } finally {
      setActionBusy(false);
    }
  };

  if (status.isAnalyzing === true) {
    const fallbackPct =
      typeof queueStatus === 'object' && queueStatus !== null && 'Analyzing' in queueStatus
        ? queueStatus.Analyzing
        : null;
    const tooltip = buildCompactTooltip(progress, status.label);

    return (
      <Popover>
        <PopoverTrigger asChild>
          <Badge
            asChild
            variant={status.variant}
            className={cn(
              className,
              'relative z-10 cursor-pointer hover:ring-[1.5px] hover:ring-primary/40',
            )}
          >
            <button
              type="button"
              title={tooltip}
              onClick={(event) => event.stopPropagation()}
              onKeyDown={(event) => event.stopPropagation()}
              aria-label={t('library.songStatus.showAnalysisProgress', { title: song.title })}
            >
              {content}
              <ChevronDownIcon className="opacity-70 transition-transform group-data-[state=open]/badge:rotate-180" />
            </button>
          </Badge>
        </PopoverTrigger>
        <PopoverContent
          className="w-80 gap-2.5"
          align="end"
          onClick={(event) => event.stopPropagation()}
          onKeyDown={(event) => event.stopPropagation()}
        >
          <AnalyzingPopoverBody
            song={song}
            progress={progress}
            fallbackPct={fallbackPct}
            onCancel={() => void handleCancel()}
            cancelling={actionBusy}
          />
        </PopoverContent>
      </Popover>
    );
  }

  if (queueStatus === 'Queued') {
    return (
      <Popover>
        <PopoverTrigger asChild>
          <Badge
            asChild
            variant={status.variant}
            className={cn(className, 'relative z-10 cursor-pointer')}
          >
            <button
              type="button"
              onClick={(event) => event.stopPropagation()}
              onKeyDown={(event) => event.stopPropagation()}
              aria-label={t('library.songStatus.showAnalysisProgress', { title: song.title })}
            >
              {content}
              <ChevronDownIcon className="opacity-60 transition-transform group-data-[state=open]/badge:rotate-180" />
            </button>
          </Badge>
        </PopoverTrigger>
        <PopoverContent
          className="w-64 gap-2"
          align="end"
          onClick={(event) => event.stopPropagation()}
          onKeyDown={(event) => event.stopPropagation()}
        >
          <PopoverHeader className="flex-row items-center justify-between gap-2">
            <PopoverTitle>{t('library.songStatus.queued')}</PopoverTitle>
            <Button
              variant="destructive"
              size="sm"
              className="h-6 px-2 text-[0.7rem]"
              disabled={actionBusy}
              onClick={() => void handleCancel()}
            >
              <SquareIcon className="size-2.5" />
              {t('library.songStatus.cancel')}
            </Button>
          </PopoverHeader>
        </PopoverContent>
      </Popover>
    );
  }

  if (status.failureMessage === undefined) {
    return (
      <Badge variant={status.variant} className={className}>
        {content}
      </Badge>
    );
  }

  return (
    <Popover>
      <PopoverTrigger asChild>
        <Badge
          asChild
          variant={status.variant}
          className={cn(
            className,
            'relative z-10 cursor-pointer hover:bg-destructive/25 hover:ring-[1.5px] hover:ring-destructive/30',
          )}
        >
          <button
            type="button"
            onClick={(event) => event.stopPropagation()}
            onKeyDown={(event) => event.stopPropagation()}
            aria-label={t('library.songStatus.showFailureLog', { title: song.title })}
          >
            {content}
            <ChevronDownIcon className="opacity-60 transition-transform group-data-[state=open]/badge:rotate-180" />
          </button>
        </Badge>
      </PopoverTrigger>
      <PopoverContent
        className="w-80 gap-2"
        align="end"
        onClick={(event) => event.stopPropagation()}
        onKeyDown={(event) => event.stopPropagation()}
      >
        <FailureLog
          song={song}
          message={status.failureMessage}
          errorStage={progress?.error_stage}
          errorModel={progress?.error_model}
          onRetry={() => void handleRetry()}
          retrying={actionBusy}
        />
      </PopoverContent>
    </Popover>
  );
}
