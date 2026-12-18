/**
 * Classic playback reads the song from location state. Session playback loads
 * shared state when the same route has the `session` query flag.
 */

import { useEffect, useState } from 'react';
import { Navigate, useLocation } from 'react-router';

import {
  isSessionPlayback,
  loadPlaybackSession,
  onPlaybackSessionChanged,
  renewPlaybackSong,
  releasePlaybackSong,
  releasePlaybackSongOnUnload,
  type PlaybackSession,
} from '@/bridge/playback-session';
import { playbackLocationStateSchema } from '@/bridge/schemas';
import { isTauri } from '@/bridge/runtime';
import { getCurrentWindow } from '@tauri-apps/api/window';
import { useConfig } from '@/shared/config/use-config';

import { PlaybackInner } from './playback-inner';

function PlaybackSessionView({
  session,
  sessionPlayback,
}: {
  session: PlaybackSession;
  sessionPlayback: boolean;
}) {
  const { data: config } = useConfig();
  const lease = session.playbackId;
  useEffect(() => {
    if (!lease) return undefined;
    const renew = () => void renewPlaybackSong(lease).catch(() => {});
    const release = () => { void releasePlaybackSong(lease).catch(() => {}); };
    const onPageHide = () => releasePlaybackSongOnUnload(lease);
    renew();
    const timer = setInterval(renew, 5000);
    window.addEventListener('pagehide', onPageHide);
    // Native session windows may be destroyed without a React unmount.
    let stop: (() => void) | undefined;
    let disposed = false;
    if (isTauri && sessionPlayback) {
      void getCurrentWindow().onCloseRequested(() => { release(); }).then((unlisten) => {
        if (disposed) unlisten(); else stop = unlisten;
      }).catch(() => {});
    }
    return () => {
      disposed = true;
      stop?.();
      clearInterval(timer);
      window.removeEventListener('pagehide', onPageHide);
      release();
    };
  }, [lease, sessionPlayback]);

  return (
    <PlaybackInner
      key={session.playbackId ?? session.song.file_hash}
      song={session.song}
      instrumental={session.instrumental}
      config={config ?? null}
      queuePlayback={session.queuePlayback}
      sessionPlayback={sessionPlayback}
      players={session.players}
    />
  );
}

export const Playback = () => {
  const location = useLocation();
  if (isSessionPlayback()) {
    return <SessionPlayback />;
  }
  const state: unknown = location.state;
  const parsedState = playbackLocationStateSchema.safeParse(state);

  if (!parsedState.success) {
    return <Navigate to="/" replace />;
  }

  const { song, queuePlayback = false, playbackId, players, instrumental } = parsedState.data;
  return (
    <PlaybackSessionView
      session={{ song, queuePlayback, playbackId, players, instrumental }}
      sessionPlayback={false}
    />
  );
};

const SessionPlayback = () => {
  const [session, setSession] = useState<PlaybackSession | null>();

  useEffect(() => {
    const lifecycle = { cancelled: false };
    let unlisten: (() => void) | undefined;

    void (async () => {
      try {
        const stop = await onPlaybackSessionChanged(setSession);
        if (lifecycle.cancelled) {
          stop();
          return;
        }
        unlisten = stop;
        setSession(await loadPlaybackSession());
      } catch {
        setSession(null);
      }
    })();

    return () => {
      lifecycle.cancelled = true;
      unlisten?.();
    };
  }, []);

  if (session === undefined) {
    return null;
  }
  if (session === null) {
    return <Navigate to="/" replace />;
  }
  return <PlaybackSessionView session={session} sessionPlayback />;
};

