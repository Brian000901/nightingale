import { t } from '@/i18n';

// These numbers are legacy analyzer phase markers, not measured completion.
// All song-analysis surfaces share this mapping; only model downloads show %.
export function analysisStageLabel(marker?: number | null): string {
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
