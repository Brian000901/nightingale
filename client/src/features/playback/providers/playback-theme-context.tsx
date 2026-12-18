/**
 * Owns visual background selection, Pixabay flavor, and playable song-video path.
 */

import { useQueryClient } from '@tanstack/react-query';
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react';
import { toast } from 'sonner';

import { listenSongBackgroundUpdated, setSongCustomBackground } from '@/bridge/online-import';
import { ensurePlayableSourceVideo } from '@/bridge/playback';
import {
  createPlaybackThemes,
  initialThemeKey,
  nextThemeKey,
  selectionForTheme,
  themeKey,
  type PlaybackTheme,
} from '@/features/playback/components/theme';
import { usePlaybackConfigPersist } from '@/features/playback/hooks/use-playback-config-persist';
import {
  FLAVORS,
  getNextFlavor,
  isVideoFlavor,
  type VideoFlavor,
} from '@/features/playback/lib/video-flavor';
import { t } from '@/i18n';
import { CONFIG, SONGS } from '@/shared/query-keys';
import type { AppConfig } from '@/types/AppConfig';
import type { Song } from '@/types/Song';

export type PlaybackThemeState = {
  theme: PlaybackTheme;
  themes: readonly PlaybackTheme[];
  videoFlavor: VideoFlavor;
  sourceVideoPath: string | undefined;
  sourceVideoTempoRatio: number;
  songCustomBackgroundId: string | null;
  songFileHash: string;
  songTitle: string;
  songIsVideo: boolean;
};

export type PlaybackThemeActions = {
  cycleTheme: () => void;
  cycleFlavor: () => void;
  selectTheme: (key: string) => void;
  selectFlavor: (key: string) => void;
  revertToOriginalVideo: () => Promise<void>;
  setSongBackground: (backgroundId: string | null) => Promise<void>;
};

const ThemeStateContext = createContext<PlaybackThemeState | null>(null);
const ThemeActionsContext = createContext<PlaybackThemeActions | null>(null);

type PlaybackThemeProviderProps = {
  song: Song;
  config: AppConfig | null;
  children: ReactNode;
};

type PlayableVideo = { fileHash: string; path: string };

function resolveSourceVideoPath(
  song: Song,
  playableVideo: PlayableVideo | null,
): string | undefined {
  if (!song.is_video) {
    return undefined;
  }
  return playableVideo?.fileHash === song.file_hash ? playableVideo.path : song.path;
}

function nextKeyAfterSongBackgroundChange(
  backgroundId: string | null,
  isVideo: boolean,
  previousKey: string,
): string {
  if (backgroundId !== null && backgroundId !== '') {
    return `custom:${backgroundId}`;
  }
  return isVideo ? 'source' : previousKey;
}

export function PlaybackThemeProvider({ song, config, children }: PlaybackThemeProviderProps) {
  const queryClient = useQueryClient();
  const fileHash = song.file_hash;
  const themes = useMemo(
    () => createPlaybackThemes(config?.custom_backgrounds ?? [], song.is_video),
    [config?.custom_backgrounds, song.is_video],
  );
  const [songCustomBackgroundId, setSongCustomBackgroundId] = useState<string | null>(
    song.custom_background_id ?? null,
  );
  const [currentThemeKey, setCurrentThemeKey] = useState(() =>
    initialThemeKey({
      themes,
      hasSourceVideo: song.is_video,
      selection: config?.last_background,
      legacyIndex: config?.last_theme ?? 0,
      customBackgroundId: song.custom_background_id ?? null,
    }),
  );
  const [flavorIndex, setFlavorIndex] = useState(config?.last_video_flavor ?? 0);
  const [playableVideo, setPlayableVideo] = useState<PlayableVideo | null>(null);
  const persistConfig = usePlaybackConfigPersist(config);

  useEffect(() => {
    if (!song.is_video) {
      return undefined;
    }

    let cancelled = false;
    void ensurePlayableSourceVideo(fileHash)
      .then((path) => {
        if (!cancelled && typeof path === 'string' && path !== '') {
          setPlayableVideo({ fileHash, path });
        }
        return undefined;
      })
      .catch(() => {});

    return () => {
      cancelled = true;
    };
  }, [fileHash, song.is_video]);

  useEffect(() => {
    let active = true;
    let unlisten: (() => void) | undefined;

    void listenSongBackgroundUpdated((payload) => {
      if (!active || payload.file_hash !== fileHash) {
        return;
      }
      void queryClient.invalidateQueries({ queryKey: CONFIG });
      void queryClient.invalidateQueries({ queryKey: SONGS });
      setSongCustomBackgroundId(payload.background_id);
      setCurrentThemeKey((prev) =>
        nextKeyAfterSongBackgroundChange(payload.background_id, song.is_video, prev),
      );
    })
      .then((fn) => {
        if (active) {
          unlisten = fn;
        } else {
          fn();
        }
        return undefined;
      })
      .catch(() => {});

    return () => {
      active = false;
      unlisten?.();
    };
  }, [fileHash, queryClient, song.is_video]);

  const defaultFallbackTheme =
    (song.is_video ? themes.find((candidate) => candidate.kind === 'source') : undefined) ??
    themes[0];
  const theme =
    themes.find((candidate) => themeKey(candidate) === currentThemeKey) ?? defaultFallbackTheme;
  const sourceVideoPath = resolveSourceVideoPath(song, playableVideo);

  const selectTheme = useCallback(
    (key: string) => {
      const next = themes.find((candidate) => themeKey(candidate) === key);
      if (!next) {
        return;
      }
      setCurrentThemeKey(key);
      const selection = selectionForTheme(next);
      if (selection) {
        persistConfig({ last_background: selection });
      }
    },
    [persistConfig, themes],
  );

  const selectFlavor = useCallback(
    (key: string) => {
      if (!isVideoFlavor(key)) {
        return;
      }
      const index = FLAVORS.indexOf(key);
      setFlavorIndex(index);
      persistConfig({ last_video_flavor: index });
    },
    [persistConfig],
  );

  const setSongBackground = useCallback(
    async (backgroundId: string | null): Promise<void> => {
      try {
        const updated = await setSongCustomBackground(fileHash, backgroundId);
        const nextBgId = updated.custom_background_id ?? null;
        setSongCustomBackgroundId(nextBgId);
        setCurrentThemeKey((prev) =>
          nextKeyAfterSongBackgroundChange(nextBgId, song.is_video, prev),
        );
        void queryClient.invalidateQueries({ queryKey: CONFIG });
        void queryClient.invalidateQueries({ queryKey: SONGS });
      } catch (error) {
        toast.error(
          t('playback.background.updateFailed', {
            error: error instanceof Error ? error.message : String(error),
          }),
        );
      }
    },
    [fileHash, queryClient, song.is_video],
  );

  const revertToOriginalVideo = useCallback(async (): Promise<void> => {
    if (songCustomBackgroundId !== null) {
      await setSongBackground(null);
      return;
    }
    if (song.is_video) {
      setCurrentThemeKey('source');
    }
  }, [setSongBackground, song.is_video, songCustomBackgroundId]);

  const cycleTheme = useCallback(() => {
    selectTheme(nextThemeKey(themes, themeKey(theme)));
  }, [selectTheme, theme, themes]);

  const cycleFlavor = useCallback(() => {
    selectFlavor(getNextFlavor(FLAVORS[flavorIndex % FLAVORS.length]));
  }, [flavorIndex, selectFlavor]);

  const stateValue = useMemo<PlaybackThemeState>(
    () => ({
      theme,
      themes,
      videoFlavor: FLAVORS[flavorIndex % FLAVORS.length],
      sourceVideoPath,
      sourceVideoTempoRatio: song.tempo,
      songCustomBackgroundId,
      songFileHash: fileHash,
      songTitle: song.title,
      songIsVideo: song.is_video,
    }),
    [
      theme,
      themes,
      flavorIndex,
      sourceVideoPath,
      song.tempo,
      songCustomBackgroundId,
      fileHash,
      song.title,
      song.is_video,
    ],
  );

  const actionsValue = useMemo<PlaybackThemeActions>(
    () => ({
      cycleTheme,
      cycleFlavor,
      selectTheme,
      selectFlavor,
      revertToOriginalVideo,
      setSongBackground,
    }),
    [cycleFlavor, cycleTheme, revertToOriginalVideo, selectFlavor, selectTheme, setSongBackground],
  );

  return (
    <ThemeStateContext.Provider value={stateValue}>
      <ThemeActionsContext.Provider value={actionsValue}>{children}</ThemeActionsContext.Provider>
    </ThemeStateContext.Provider>
  );
}

export function usePlaybackThemeState(): PlaybackThemeState {
  const ctx = useContext(ThemeStateContext);
  if (!ctx) {
    throw new Error('usePlaybackThemeState must be used within a PlaybackThemeProvider');
  }
  return ctx;
}

export function usePlaybackThemeActions(): PlaybackThemeActions {
  const ctx = useContext(ThemeActionsContext);
  if (!ctx) {
    throw new Error('usePlaybackThemeActions must be used within a PlaybackThemeProvider');
  }
  return ctx;
}
