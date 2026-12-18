import { Loader2Icon } from 'lucide-react';
import prettyBytes from 'pretty-bytes';

import { t } from '@/i18n';
import { Progress } from '@/shared/components/ui/progress';
import type { OnlineImportProgress } from '@/types/OnlineImportProgress';

export function onlineDownloadStage(progress?: OnlineImportProgress | null): string {
  switch (progress?.stage) {
    case 'validating': return t('onlineImport.progress.validating');
    case 'probing': return t('onlineImport.progress.probing');
    case 'downloading': return t('onlineImport.progress.downloading');
    case 'merging': return t('onlineImport.progress.merging');
    case 'finalizing': return t('onlineImport.progress.finalizing');
    case 'completed':
    case 'done': return t('onlineImport.progress.saving');
    default: return t('onlineImport.starting');
  }
}

/** Percent and bytes refer to the active media file. Other stages have no
 * measured progress, including hashing and merging video/audio. */
export function OnlineDownloadProgress({ progress }: { progress?: OnlineImportProgress | null }) {
  const downloading = progress?.stage === 'downloading';
  const rawPercent = progress?.percent;
  const percent = downloading && rawPercent != null && Number.isFinite(rawPercent)
    ? Math.min(100, Math.max(0, rawPercent))
    : null;
  const downloaded = progress?.downloaded_bytes ?? null;
  const total = progress?.total_bytes ?? null;
  const bytes = downloaded === null ? null : total !== null && total > 0
    ? `${prettyBytes(downloaded)} / ${progress?.estimated ? "~" : ""}${prettyBytes(total)}`
    : prettyBytes(downloaded);
  const details = [bytes, progress?.speed, progress?.eta && `ETA ${progress.eta}`].filter(Boolean).join(' · ');

  return (
    <div role="status" className="flex min-w-0 flex-col gap-1.5 text-xs text-muted-foreground">
      <div className="flex items-center justify-between gap-2">
        <span className="flex min-w-0 items-center gap-1">
          <Loader2Icon className="size-3 shrink-0 animate-spin" aria-hidden="true" />
          <span className="truncate">{onlineDownloadStage(progress)}</span>
        </span>
        {percent !== null && <span className="shrink-0 tabular-nums">{progress?.estimated ? "~" : ""}{percent.toFixed(1)}%</span>}
      </div>
      {downloading && <Progress value={percent} className="h-1.5" />}
      {downloading && details && <p className="truncate text-[11px] tabular-nums" title={details}>{details}</p>}
    </div>
  );
}
