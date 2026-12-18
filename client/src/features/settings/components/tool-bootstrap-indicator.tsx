import { useQueryClient } from '@tanstack/react-query';
import { DownloadIcon, Loader2Icon, XIcon } from 'lucide-react';
import prettyBytes from 'pretty-bytes';
import { useEffect, useState } from 'react';

import {
  cancelToolDownload,
  listenToolProgress,
  listenToolsStatusChanged,
} from '@/bridge/tools';
import { t } from '@/i18n';
import { Button } from '@/shared/components/ui/button';
import { Progress } from '@/shared/components/ui/progress';
import { ONLINE_AUTH_OVERVIEW, TOOLS_STATUS } from '@/shared/query-keys';
import type { ToolKind } from '@/types/ToolKind';
import type { ToolProgressEvent } from '@/types/ToolProgressEvent';

const ACTIVE_STATES = new Set(['checking', 'downloading', 'verifying', 'installing']);

export const isToolProgressActive = (ev: ToolProgressEvent | undefined): boolean =>
  ev !== undefined && ACTIVE_STATES.has(ev.state);

export const formatToolProgressBytes = (ev: ToolProgressEvent): string => {
  if (ev.totalBytes !== null && ev.totalBytes > 0) {
    return `${prettyBytes(ev.bytesDownloaded)} / ${prettyBytes(ev.totalBytes)}`;
  }
  if (ev.bytesDownloaded > 0) {
    return prettyBytes(ev.bytesDownloaded);
  }
  return '';
};

/**
 * Non-blocking floating status pill shown while managed tools download or
 * update in the background. Never blocks navigation or playback.
 */
export const ToolBootstrapIndicator = () => {
  const queryClient = useQueryClient();
  const [activeByTool, setActiveByTool] = useState<Partial<Record<ToolKind, ToolProgressEvent>>>(
    {},
  );

  useEffect(() => {
    let active = true;
    let unlistenProgress: (() => void) | undefined;
    let unlistenStatus: (() => void) | undefined;

    void listenToolProgress((ev) => {
      if (!active) {
        return;
      }
      setActiveByTool((prev) => {
        const next = { ...prev };
        if (ACTIVE_STATES.has(ev.state) && !ev.blocking) {
          next[ev.tool] = ev;
        } else {
          delete next[ev.tool];
        }
        return next;
      });
    }).then((fn) => {
      if (active) {
        unlistenProgress = fn;
      } else {
        fn();
      }
    });

    void listenToolsStatusChanged((overview) => {
      if (!active) {
        return;
      }
      queryClient.setQueryData(TOOLS_STATUS, overview);
      void queryClient.invalidateQueries({ queryKey: ONLINE_AUTH_OVERVIEW });
    }).then((fn) => {
      if (active) {
        unlistenStatus = fn;
      } else {
        fn();
      }
    });

    return () => {
      active = false;
      unlistenProgress?.();
      unlistenStatus?.();
    };
  }, [queryClient]);

  const activeItems = Object.values(activeByTool).filter(
    (item): item is ToolProgressEvent => item !== undefined,
  );

  if (activeItems.length === 0) {
    return null;
  }

  const primary = activeItems[0];
  const bytesLabel = formatToolProgressBytes(primary);

  return (
    <div
      role="status"
      aria-live="polite"
      className="fixed right-4 bottom-4 z-40 flex w-72 flex-col gap-1.5 rounded-lg border bg-popover/95 p-3 text-popover-foreground shadow-lg backdrop-blur"
    >
      <div className="flex items-center justify-between gap-2 text-xs font-medium">
        <span className="flex items-center gap-1.5 truncate">
          <Loader2Icon className="size-3.5 shrink-0 animate-spin text-primary" aria-hidden="true" />
          <span className="truncate">{primary.message}</span>
        </span>
        {primary.percent !== null && (
          <span className="shrink-0 font-mono text-muted-foreground">{primary.percent}%</span>
        )}
      </div>
      <Progress value={primary.percent ?? 15} className="h-1.5" />
      <div className="flex items-center justify-between text-[11px] text-muted-foreground">
        <span>{bytesLabel || t('tools.backgroundUpdating')}</span>
        {activeItems.length > 1 && <span>+{activeItems.length - 1}</span>}
      </div>
    </div>
  );
};

type BlockingToolProgressCardProps = {
  progress: ToolProgressEvent;
  onCancel?: () => void;
};

/**
 * Blocking-but-cancellable progress panel displayed inline when an operation
 * (such as Online Import or Auth Test) is waiting on a missing tool download.
 */
export const BlockingToolProgressCard = ({
  progress,
  onCancel,
}: BlockingToolProgressCardProps) => {
  const bytesLabel = formatToolProgressBytes(progress);

  const handleCancel = () => {
    void cancelToolDownload(progress.tool);
    onCancel?.();
  };

  return (
    <div className="flex flex-col gap-2 rounded-lg border bg-muted/30 p-3">
      <div className="flex items-center justify-between gap-2 text-xs">
        <span className="flex items-center gap-1.5 font-medium">
          <DownloadIcon className="size-3.5 text-primary" aria-hidden="true" />
          <span>{progress.message}</span>
        </span>
        <Button
          type="button"
          variant="ghost"
          size="xs"
          onClick={handleCancel}
          className="h-6 px-2 text-xs"
        >
          <XIcon className="size-3" aria-hidden="true" />
          {t('common.actions.cancel')}
        </Button>
      </div>
      <Progress value={progress.percent ?? 15} className="h-2" />
      <div className="flex items-center justify-between text-[11px] text-muted-foreground">
        <span className="capitalize">{progress.state}</span>
        <span className="font-mono">
          {bytesLabel}
          {progress.percent !== null ? ` (${progress.percent}%)` : ''}
        </span>
      </div>
    </div>
  );
};
