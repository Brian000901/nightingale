import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  AlertTriangleIcon,
  CheckCircle2Icon,
  DownloadIcon,
  Loader2Icon,
  RefreshCwIcon,
  RotateCcwIcon,
  WrenchIcon,
  XIcon,
} from 'lucide-react';
import { useEffect, useState } from 'react';
import { toast } from 'sonner';

import {
  TOOL_PATH_OVERRIDES_SUPPORTED,
  cancelToolDownload,
  checkToolUpdates,
  ensureTool,
  getToolsStatus,
  listenToolProgress,
  redownloadTool,
  setToolOverridePath,
  updateTool,
} from '@/bridge/tools';
import {
  formatToolProgressBytes,
  isToolProgressActive,
} from '@/features/settings/components/tool-bootstrap-indicator';
import { t } from '@/i18n';
import { Alert, AlertDescription, AlertTitle } from '@/shared/components/ui/alert';
import { Badge } from '@/shared/components/ui/badge';
import { Button } from '@/shared/components/ui/button';
import { Input } from '@/shared/components/ui/input';
import { Progress } from '@/shared/components/ui/progress';
import { ONLINE_AUTH_OVERVIEW, TOOLS_STATUS } from '@/shared/query-keys';
import type { ToolKind } from '@/types/ToolKind';
import type { ToolProgressEvent } from '@/types/ToolProgressEvent';
import type { ToolSource } from '@/types/ToolSource';
import type { ToolState } from '@/types/ToolState';
import type { ToolStatusInfo } from '@/types/ToolStatusInfo';

const sourceBadgeLabel = (source: ToolSource): string => {
  switch (source) {
    case 'configured':
      return t('tools.source.configured');
    case 'bundled':
      return t('tools.source.bundled');
    case 'managed':
      return t('tools.source.managed');
    case 'path':
      return t('tools.source.path');
  }
};

const stateBadge = (state: ToolState) => {
  switch (state) {
    case 'ready':
      return (
        <Badge
          variant="outline"
          className="border-emerald-500/30 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
        >
          <CheckCircle2Icon className="size-3" aria-hidden="true" />
          {t('tools.state.ready')}
        </Badge>
      );
    case 'checking':
    case 'downloading':
    case 'verifying':
    case 'installing':
      return (
        <Badge variant="secondary">
          <Loader2Icon className="size-3 animate-spin" aria-hidden="true" />
          {t(`tools.state.${state}`)}
        </Badge>
      );
    case 'failed':
      return (
        <Badge variant="destructive">
          <AlertTriangleIcon className="size-3" aria-hidden="true" />
          {t('tools.state.failed')}
        </Badge>
      );
    case 'cancelled':
      return <Badge variant="outline">{t('tools.state.cancelled')}</Badge>;
    case 'missing':
      return (
        <Badge
          variant="outline"
          className="border-amber-500/30 bg-amber-500/15 text-amber-700 dark:text-amber-300"
        >
          <AlertTriangleIcon className="size-3" aria-hidden="true" />
          {t('tools.state.missing')}
        </Badge>
      );
  }
};

const formatLastChecked = (unix: bigint | null): string => {
  if (unix === null || unix <= 0n) {
    return t('tools.neverChecked');
  }
  const unixMs = Number(unix) * 1000;
  if (!Number.isSafeInteger(unixMs)) {
    return t('tools.neverChecked');
  }
  return new Date(unixMs).toLocaleString();
};

type ToolRowProps = {
  item: ToolStatusInfo;
  liveProgress?: ToolProgressEvent;
  onRefresh: () => void;
};

const ToolRow = ({ item, liveProgress, onRefresh }: ToolRowProps) => {
  const [overrideInput, setOverrideInput] = useState(item.configuredPath ?? '');

  useEffect(() => {
    setOverrideInput(item.configuredPath ?? '');
  }, [item.configuredPath]);

  const busy = isToolProgressActive(liveProgress);

  const downloadMutation = useMutation({
    mutationFn: () =>
      item.resolvedSource === null ? ensureTool(item.tool, true) : redownloadTool(item.tool),
    onSuccess: () => {
      toast.success(t('tools.toastReady', { name: item.displayName }));
      onRefresh();
    },
    onError: (err: Error) => {
      toast.error(err.message);
      onRefresh();
    },
  });

  const updateMutation = useMutation({
    mutationFn: () => updateTool(item.tool),
    onSuccess: () => {
      toast.success(t('tools.toastUpdated', { name: item.displayName }));
      onRefresh();
    },
    onError: (err: Error) => {
      toast.error(err.message);
      onRefresh();
    },
  });

  const overrideMutation = useMutation({
    mutationFn: (path: string | null) => setToolOverridePath(item.tool, path),
    onSuccess: () => {
      toast.success(t('tools.toastOverrideSaved', { name: item.displayName }));
      onRefresh();
    },
    onError: (err: Error) => {
      toast.error(err.message);
    },
  });

  const isMutating =
    busy || downloadMutation.isPending || updateMutation.isPending || overrideMutation.isPending;

  const effectiveState: ToolState = liveProgress?.state ?? item.state;
  const effectiveError = liveProgress?.error ?? item.error;

  return (
    <div className="flex flex-col gap-3 rounded-lg border bg-card p-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex flex-col gap-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-semibold text-foreground">{item.displayName}</span>
            {stateBadge(effectiveState)}
            {item.resolvedSource !== null && (
              <Badge variant="secondary">{sourceBadgeLabel(item.resolvedSource)}</Badge>
            )}
            {item.availableUpdate !== null && (
              <Badge
                variant="outline"
                className="border-sky-500/30 bg-sky-500/15 text-sky-700 dark:text-sky-300"
              >
                {t('tools.updateAvailable', { version: item.availableUpdate })}
              </Badge>
            )}
          </div>
          {item.sourceLabel !== null && (
            <span className="text-xs text-muted-foreground">{item.sourceLabel}</span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {busy ? (
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => void cancelToolDownload(item.tool)}
            >
              <XIcon className="size-3.5" aria-hidden="true" />
              {t('common.actions.cancel')}
            </Button>
          ) : (
            <>
              {item.availableUpdate !== null && (
                <Button
                  type="button"
                  size="sm"
                  disabled={isMutating}
                  onClick={() => updateMutation.mutate()}
                >
                  <DownloadIcon className="size-3.5" aria-hidden="true" />
                  {t('tools.updateNow')}
                </Button>
              )}
              <Button
                type="button"
                variant={item.resolvedSource === null ? 'default' : 'outline'}
                size="sm"
                disabled={isMutating}
                onClick={() => downloadMutation.mutate()}
              >
                {item.resolvedSource === null ? (
                  <>
                    <DownloadIcon className="size-3.5" aria-hidden="true" />
                    {t('tools.download')}
                  </>
                ) : (
                  <>
                    <RotateCcwIcon className="size-3.5" aria-hidden="true" />
                    {t('tools.redownload')}
                  </>
                )}
              </Button>
            </>
          )}
        </div>
      </div>

      <div className="grid gap-1.5 text-xs text-muted-foreground sm:grid-cols-2">
        <div className="flex items-center gap-1.5">
          <span className="font-medium text-foreground">{t('tools.installedVersion')}:</span>
          <span className="font-mono">{item.installedVersion ?? '—'}</span>
        </div>
        <div className="flex items-center gap-1.5">
          <span className="font-medium text-foreground">{t('tools.pinnedVersion')}:</span>
          <span className="font-mono">{item.pinnedVersion ?? '—'}</span>
        </div>
        <div className="flex items-center gap-1.5 sm:col-span-2">
          <span className="shrink-0 font-medium text-foreground">{t('tools.resolvedPath')}:</span>
          <span className="truncate font-mono" title={item.resolvedPath ?? undefined}>
            {item.resolvedPath ?? t('tools.notResolved')}
          </span>
        </div>
      </div>

      {busy && liveProgress !== undefined && (
        <div className="flex flex-col gap-1.5">
          <Progress value={liveProgress.percent ?? 15} className="h-2" />
          <div className="flex items-center justify-between text-xs text-muted-foreground">
            <span>{liveProgress.message}</span>
            <span className="font-mono">
              {formatToolProgressBytes(liveProgress)}
              {liveProgress.percent !== null ? ` (${liveProgress.percent}%)` : ''}
            </span>
          </div>
        </div>
      )}

      {effectiveError !== null && !busy && (
        <Alert variant="destructive">
          <AlertTriangleIcon className="size-4" aria-hidden="true" />
          <AlertTitle>{effectiveError.message}</AlertTitle>
          <AlertDescription className="flex flex-col gap-2">
            <span>{effectiveError.fallbackNote}</span>
            <div>
              <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={() => downloadMutation.mutate()}
              >
                <RefreshCwIcon className="size-3.5" aria-hidden="true" />
                {t('common.actions.retry')}
              </Button>
            </div>
          </AlertDescription>
        </Alert>
      )}

      {TOOL_PATH_OVERRIDES_SUPPORTED ? (
        <div className="flex flex-col gap-1.5 border-t pt-3">
          <span className="text-xs font-medium text-foreground">{t('tools.overridePathLabel')}</span>
          <div className="flex flex-wrap items-center gap-2">
            <Input
              value={overrideInput}
              onChange={(e) => setOverrideInput(e.target.value)}
              placeholder={t('tools.overridePathPlaceholder')}
              className="h-8 flex-1 font-mono text-xs"
              disabled={isMutating}
            />
            <Button
              type="button"
              variant="secondary"
              size="sm"
              disabled={isMutating || overrideInput.trim() === (item.configuredPath ?? '')}
              onClick={() => overrideMutation.mutate(overrideInput.trim() || null)}
            >
              {t('common.actions.save')}
            </Button>
            {item.configuredPath !== null && (
              <Button
                type="button"
                variant="ghost"
                size="sm"
                disabled={isMutating}
                onClick={() => {
                  setOverrideInput('');
                  overrideMutation.mutate(null);
                }}
              >
                {t('tools.clearOverride')}
              </Button>
            )}
          </div>
        </div>
      ) : (
        <p className="border-t pt-2 text-[11px] text-muted-foreground">
          {t('tools.serverManagedNote')}
        </p>
      )}
    </div>
  );
};

export const ToolsSettings = () => {
  const queryClient = useQueryClient();
  const [progressByTool, setProgressByTool] = useState<
    Partial<Record<ToolKind, ToolProgressEvent>>
  >({});

  const { data, isLoading, refetch } = useQuery({
    queryKey: TOOLS_STATUS,
    queryFn: getToolsStatus,
  });

  useEffect(() => {
    let active = true;
    let unlisten: (() => void) | undefined;

    void listenToolProgress((ev) => {
      if (!active) {
        return;
      }
      setProgressByTool((prev) => ({ ...prev, [ev.tool]: ev }));
    }).then((fn) => {
      if (active) {
        unlisten = fn;
      } else {
        fn();
      }
    });

    return () => {
      active = false;
      unlisten?.();
    };
  }, []);

  const refreshAll = () => {
    void refetch();
    void queryClient.invalidateQueries({ queryKey: ONLINE_AUTH_OVERVIEW });
  };

  const checkUpdatesMutation = useMutation({
    mutationFn: () => checkToolUpdates(true),
    onSuccess: (overview) => {
      queryClient.setQueryData(TOOLS_STATUS, overview);
      const count = overview.tools.filter((item) => item.availableUpdate !== null).length;
      toast.success(
        count > 0 ? t('tools.toastUpdatesFound', { count }) : t('tools.toastUpToDate'),
      );
    },
    onError: (err: Error) => {
      toast.error(err.message);
    },
  });

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border bg-muted/20 p-3">
        <div className="flex flex-col gap-0.5">
          <div className="flex items-center gap-1.5 text-sm font-semibold">
            <WrenchIcon className="size-4 text-muted-foreground" aria-hidden="true" />
            <span>{t('tools.sectionTitle')}</span>
          </div>
          <p className="text-xs text-muted-foreground">{t('tools.sectionDescription')}</p>
          <span className="text-[11px] text-muted-foreground">
            {t('tools.lastChecked', { time: formatLastChecked(data?.lastCheckedUnix ?? null) })}
          </span>
        </div>

        <Button
          type="button"
          variant="outline"
          size="sm"
          disabled={checkUpdatesMutation.isPending}
          onClick={() => checkUpdatesMutation.mutate()}
        >
          <RefreshCwIcon
            className={`size-3.5 ${checkUpdatesMutation.isPending ? 'animate-spin' : ''}`}
            aria-hidden="true"
          />
          {t('tools.checkUpdates')}
        </Button>
      </div>

      {isLoading && <p className="text-sm text-muted-foreground">{t('tools.loading')}</p>}

      {data !== undefined && (
        <div className="flex flex-col gap-3">
          {data.tools.map((item) => (
            <ToolRow
              key={item.tool}
              item={item}
              liveProgress={progressByTool[item.tool]}
              onRefresh={refreshAll}
            />
          ))}
        </div>
      )}
    </div>
  );
};
