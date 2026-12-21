import { t } from '@/i18n';
import type { AnalysisLive } from '@/types/AnalysisLive';
import type { QueuedStatus } from '@/types/QueuedStatus';
import type { Song } from '@/types/Song';

// These numbers are legacy analyzer phase markers, not measured completion.
// All song-analysis surfaces share this mapping; only model downloads show %.
function markerLabel(marker?: number | null): string {
  if (marker == null || !Number.isFinite(marker)) return t('library.songStatus.analyzing');
  if (marker >= 90) return t('analysis.stage.finalizing');
  if (marker === 82) return t('analysis.stage.loadingAlignmentModel');
  if (marker >= 81) return t('analysis.stage.aligning');
  if (marker >= 80) return t('analysis.stage.loadingAlignmentModel');
  if (marker >= 75) return t('analysis.stage.preparingAlignment');
  if (marker >= 60) return t('analysis.stage.transcribing');
  if (marker >= 59) return t('analysis.stage.loadingSpeechModel');
  if (marker >= 58) return t('analysis.stage.detectingLanguage');
  if (marker >= 56) return t('analysis.stage.detectingVocals');
  if (marker >= 55) return t('analysis.stage.loadingLyricsAudio');
  if (marker >= 45) return t('analysis.stage.savingStems');
  if (marker >= 20) return t('analysis.stage.separating');
  if (marker >= 10) return t('analysis.stage.preparingAudio');
  if (marker >= 5) return t('analysis.stage.loadingSeparationModel');
  if (marker >= 3) return t('analysis.stage.detectingKey');
  if (marker === 2) return t('analysis.stage.startingAnalyzer');
  if (marker === 1) return t('analysis.stage.fetchingLyrics');
  return t('analysis.stage.preparing');
}

export function providerLabel(provider?: string | null): string | undefined {
  switch (provider) {
    case 'youtube_manual':
      return 'YouTube CC';
    case 'netease':
      return 'NetEase';
    case 'lrclib':
      return 'LRCLIB';
    case 'utaten':
      return 'UtaTen';
    case 'provided':
      return t('analysis.result.provided');
    default:
      return undefined;
  }
}

export function analysisStageLabel(marker?: number | null, live?: AnalysisLive | null): string {
  const source = providerLabel(live?.provider);
  const transcribing =
    live?.phase === 'transcribing' || (marker != null && marker >= 60 && marker < 75);
  if (transcribing && !source) return `${t('analysis.stage.transcribing')} · Qwen3-ASR`;
  if (source && (live?.phase === 'checking' || (marker != null && marker >= 55 && marker < 60))) {
    return `${t('analysis.stage.checkingLyrics')} · ${source}`;
  }
  const stage = markerLabel(marker);
  return source && marker != null && marker >= 75 && marker < 90 ? `${stage} · ${source}` : stage;
}

export function songAnalysisLabel(song: Song, status?: QueuedStatus, live?: AnalysisLive): string {
  if (status === 'Queued') return t('library.libraryToolbar.queued');
  if (typeof status === 'object') {
    if ('Analyzing' in status) return analysisStageLabel(status.Analyzing, live);
    if ('Failed' in status) return t('analysis.details.failed');
  }
  if (!song.is_analyzed) return t('library.libraryToolbar.notAnalyzed');
  if (song.lyrics_error) return t('library.songStatus.readyWithoutLyrics');
  const source =
    song.no_stems && song.transcript_source === 'Generated'
      ? t('analysis.result.instrumental')
      : (providerLabel(song.lyrics_provider) ??
        (song.transcript_source === 'Generated'
          ? t('analysis.result.ai')
          : song.transcript_source === 'Lyrics'
            ? t('analysis.result.lyrics')
            : song.transcript_source === 'Lrc'
              ? 'LRC'
              : song.transcript_source === 'Usdx'
                ? 'UltraStar'
                : undefined));
  return source ? `${t('library.songStatus.ready')} · ${source}` : t('library.songStatus.ready');
}
