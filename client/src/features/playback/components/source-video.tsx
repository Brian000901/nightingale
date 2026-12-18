import { useEffect, useRef, useState } from 'react';

import { playbackAdapter } from '@/bridge/playback';
import { useBackgroundLifecycle } from '@/features/playback/components/background-lifecycle-context';
import { useSourceVideoSync } from '@/features/playback/hooks/use-source-video-sync';
import { VIDEO_CLASS_NAME } from '@/features/playback/lib/video-styles';
import { usePlaybackThemeState } from '@/features/playback/providers/playback-theme-context';
import {
  usePlaybackTransportActions,
  usePlaybackTransportState,
} from '@/features/playback/providers/playback-transport-context';
import type { BackgroundFit } from '@/types/BackgroundFit';

type SourceVideoProps = {
  isActive: boolean;
  fit: BackgroundFit;
};

const playableSource = (path: string | undefined, src: string | null): src is string =>
  typeof path === 'string' && path !== '' && typeof src === 'string' && src !== '';

function useMediaUrl(filePath: string): string | null {
  const [media, setMedia] = useState<{ filePath: string; src: string } | null>(null);

  useEffect(() => {
    let cancelled = false;

    void playbackAdapter.init().then(() => {
      if (!cancelled) {
        setMedia({ filePath, src: playbackAdapter.toMediaUrl(filePath) });
      }
      return undefined;
    });

    return () => {
      cancelled = true;
    };
  }, [filePath]);

  return media?.filePath === filePath ? media.src : null;
}

export const SourceVideo = ({ isActive, fit }: SourceVideoProps) => {
  const { sourceVideoPath, sourceVideoTempoRatio } = usePlaybackThemeState();
  const { isReady, isPlaying } = usePlaybackTransportState();
  const { subscribe, getCurrentTime } = usePlaybackTransportActions();
  const { ready: markReady } = useBackgroundLifecycle();

  const videoRef = useRef<HTMLVideoElement>(null);
  const src = useMediaUrl(sourceVideoPath ?? '');

  const playWhenActive = isReady && isPlaying && isActive;

  const { ready } = useSourceVideoSync({
    videoRef,
    src: playableSource(sourceVideoPath, src) ? src : null,
    isPlaying: playWhenActive,
    tempoRatio: sourceVideoTempoRatio,
    subscribe,
    getCurrentTime,
  });

  useEffect(() => {
    if (ready && isActive) {
      markReady();
    }
  }, [isActive, markReady, ready]);

  if (!playableSource(sourceVideoPath, src)) {
    return null;
  }

  return (
    <video
      ref={videoRef}
      className={VIDEO_CLASS_NAME}
      style={{ objectFit: fit, visibility: ready && isActive ? 'visible' : 'hidden' }}
      src={src}
      muted
      playsInline
    />
  );
};
