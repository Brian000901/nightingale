/**
 * Loads the transcript for the current track and normalizes segments for display.
 */

import { useEffect, useMemo, useState } from 'react';

import { loadTranscript } from '@/bridge/playback';
import { useChineseLyricsScript } from '@/features/playback/hooks/use-chinese-lyrics-script';
import { convertChineseLyrics } from '@/features/playback/utils/chinese-lyrics';
import { splitLongSegments } from '@/features/playback/utils/transcript-segments';
import { t } from '@/i18n';
import type { Segment, Transcript } from '@/types/Transcript';

export function usePlaybackTranscript(fileHash: string, instrumental = false) {
  const [rawSegments, setRawSegments] = useState<Segment[]>([]);
  const [language, setLanguage] = useState('');
  const { script } = useChineseLyricsScript();
  const [transcriptSource, setTranscriptSource] = useState('generated');
  const [lyricsProvider, setLyricsProvider] = useState<string | null>(null);
  const [lyricsVariant, setLyricsVariant] = useState<string | null>(null);
  const [isReady, setIsReady] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (instrumental) {
      setIsReady(true);
      return undefined;
    }
    let cancelled = false;

    void loadTranscript(fileHash)
      .then((transcript: Transcript) => {
        if (!cancelled) {
          setRawSegments(transcript.segments);
          setLanguage(transcript.language);
          setTranscriptSource(transcript.source ?? 'generated');
          setLyricsProvider(transcript.lyrics_provider ?? null);
          setLyricsVariant(transcript.lyrics_variant ?? null);
          setIsReady(true);
        }
        return undefined;
      })
      .catch((reason: unknown) => {
        if (!cancelled) {
          setError(
            t('playback.lyrics.loadError', {
              error: reason instanceof Error ? reason.message : String(reason),
            }),
          );
        }
      });

    return () => {
      cancelled = true;
    };
  }, [fileHash, instrumental]);

  const segments = useMemo(() => {
    const converted = convertChineseLyrics(rawSegments, language, script);
    return language === 'mul' ? converted : splitLongSegments(converted);
  }, [rawSegments, language, script]);
  return { segments, transcriptSource, lyricsProvider, lyricsVariant, language, isReady, error };
}
