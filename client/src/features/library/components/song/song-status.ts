import { ANALYSIS_STATUS_STYLES } from '@/features/library/lib/analysis-status-styles';
import { t } from '@/i18n';
import type { AnalysisProgressSnapshot } from '@/types/AnalysisProgressSnapshot';
import type { QueuedStatus } from '@/types/QueuedStatus';
import type { Song } from '@/types/Song';

export type SongStatusInfo = {
  label: string;
  variant: 'default' | 'secondary' | 'destructive' | 'outline';
  className?: string;
  isAnalyzing?: boolean;
  isReady?: boolean;
  failureMessage?: string;
};

export function formatTranscriptSource(source: Song['transcript_source']): string {
  if (source === 'Lyrics') {
    return t('library.songStatus.aiAligned');
  }
  if (source === 'Usdx') {
    return 'USDX';
  }
  if (source === 'Lrc') {
    return 'LRC';
  }
  return t('library.songStatus.aiTranscribed');
}

export function getSongStatusInfo(
  isAnalyzed: boolean,
  queueStatus?: QueuedStatus,
  progress?: AnalysisProgressSnapshot,
): SongStatusInfo {
  if (queueStatus === 'Queued') {
    return {
      label: t('library.songStatus.queued'),
      variant: 'secondary',
      className: ANALYSIS_STATUS_STYLES.queued,
    };
  }

  if (typeof queueStatus === 'object') {
    if ('Analyzing' in queueStatus) {
      const measuredPct =
        progress && progress.status === 'running'
          ? progress.overall_pct
          : queueStatus.Analyzing;
      const isIndeterminate =
        progress?.status === 'running' &&
        (progress.indeterminate || progress.overall_pct === null);
      const label =
        isIndeterminate && measuredPct === null
          ? t('library.songStatus.analyzingIndeterminate')
          : t('library.songStatus.analyzing', { progress: measuredPct ?? queueStatus.Analyzing });
      return {
        label,
        variant: 'default',
        className: `${ANALYSIS_STATUS_STYLES.analysing} animate-pulse`,
        isAnalyzing: true,
      };
    }
    if ('Failed' in queueStatus) {
      const failureMessage = queueStatus.Failed.trim();

      return failureMessage === ''
        ? { label: t('library.songStatus.failed'), variant: 'destructive' }
        : { label: t('library.songStatus.failed'), variant: 'destructive', failureMessage };
    }
  }

  if (isAnalyzed) {
    return {
      label: t('library.songStatus.ready'),
      variant: 'default',
      className: ANALYSIS_STATUS_STYLES.analysed,
      isReady: true,
    };
  }

  return { label: t('library.songStatus.notAnalyzed'), variant: 'outline' };
}
