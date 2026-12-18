import { getCurrentWindow } from '@tauri-apps/api/window';
import { MinusIcon, SquareIcon, XIcon } from 'lucide-react';
import { useEffect, useState } from 'react';
import { useLocation } from 'react-router';

import { loadConfig, saveConfig } from '@/bridge/config';
import {
  FULLSCREEN_CHANGE_EVENT,
  isFullScreen as tauriIsFullScreen,
  setFullScreen,
  syncFullscreenViewport,
} from '@/bridge/fullScreen';
import { isSessionPlayback } from '@/bridge/playback-session';
import { isTauri } from '@/bridge/runtime';
import { minimizeWindow, triggerFrontendReady, windowImmersive } from '@/bridge/window';
import { t } from '@/i18n';

export function TauriAppShell({ children }: { children: React.ReactNode }) {
  const [fullscreen, setFullscreen] = useState(false);

  useEffect(() => {
    if (!isTauri) {
      return undefined;
    }

    const refreshFullscreen = () => {
      void windowImmersive()
        .then(setFullscreen)
        .catch(() => undefined);
    };

    void triggerFrontendReady()
      .then(async () => {
        refreshFullscreen();
        if (await windowImmersive()) {
          await syncFullscreenViewport();
        }
      })
      .catch(console.warn);
    refreshFullscreen();
    window.addEventListener(FULLSCREEN_CHANGE_EVENT, refreshFullscreen);

    return () => window.removeEventListener(FULLSCREEN_CHANGE_EVENT, refreshFullscreen);
  }, []);

  useEffect(() => {
    if (!isTauri) {
      return undefined;
    }

    let toggling = false;
    const toggleFullscreen = async (): Promise<void> => {
      if (toggling) {
        return;
      }
      toggling = true;
      try {
        const next = !(await tauriIsFullScreen());
        await setFullScreen(next);
        const actual = await tauriIsFullScreen();
        if (actual === next && !isSessionPlayback()) {
          const config = await loadConfig();
          await saveConfig({ ...config, fullscreen: actual });
        }
      } finally {
        toggling = false;
      }
    };

    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key !== 'F11') {
        return;
      }
      event.preventDefault();
      if (!event.repeat) {
        void toggleFullscreen().catch(console.warn);
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  if (!isTauri) {
    return children;
  }

  return (
    <div className="flex h-full min-h-0 flex-col">
      <TitleBar fullscreen={fullscreen} />
      <div className="flex min-h-0 flex-1 flex-col overflow-hidden">{children}</div>
    </div>
  );
}

function TitleBar({ fullscreen }: { fullscreen: boolean }) {
  const { pathname } = useLocation();
  const sessionPlayback = isSessionPlayback();
  const playbackRoute = pathname === '/playback';
  const chromeHidden = fullscreen || playbackRoute;

  useEffect(() => {
    document.documentElement.style.setProperty('--titlebar-offset', chromeHidden ? '0px' : '2rem');

    return () => {
      document.documentElement.style.removeProperty('--titlebar-offset');
    };
  }, [chromeHidden]);

  if (fullscreen || (playbackRoute && !sessionPlayback)) {
    return null;
  }

  const win = getCurrentWindow();

  if (sessionPlayback) {
    return (
      <div className="fixed right-2 top-2 z-50 flex h-8 items-center overflow-hidden rounded-md border border-border bg-background/85 shadow-md backdrop-blur-sm">
        <div
          className="h-full w-12 cursor-move border-r border-border"
          aria-hidden
          title={t('shared.window.titleBar.dragPlaybackWindow')}
          onMouseDown={() => void win.startDragging()}
        />
        <button
          type="button"
          className="inline-flex size-7 items-center justify-center text-muted-foreground transition-colors hover:bg-accent hover:text-accent-foreground"
          aria-label={t('shared.window.titleBar.minimize')}
          onClick={() => void minimizeWindow()}
        >
          <MinusIcon className="size-3.5" strokeWidth={2} />
        </button>
        <button
          type="button"
          className="inline-flex size-7 items-center justify-center text-muted-foreground transition-colors hover:bg-accent hover:text-accent-foreground"
          aria-label={t('shared.window.titleBar.maximize')}
          onClick={() => void win.toggleMaximize()}
        >
          <SquareIcon className="size-3" strokeWidth={2} />
        </button>
        <button
          type="button"
          className="inline-flex size-7 items-center justify-center text-muted-foreground transition-colors hover:bg-destructive/15 hover:text-destructive"
          aria-label={t('common.actions.close')}
          onClick={() => void win.close()}
        >
          <XIcon className="size-3.5" strokeWidth={2} />
        </button>
      </div>
    );
  }

  return (
    <header className="pointer-events-auto flex h-8 shrink-0 select-none items-stretch border-b border-border bg-background">
      <div
        className="min-h-0 min-w-0 flex-1"
        aria-hidden
        onMouseDown={() => void win.startDragging()}
      />
      <div className="flex items-center gap-0.5 pl-1 pr-1.5">
        <button
          type="button"
          className="inline-flex size-6 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-accent hover:text-accent-foreground"
          aria-label={t('shared.window.titleBar.minimize')}
          onClick={() => void minimizeWindow()}
        >
          <MinusIcon className="size-3.5" strokeWidth={2} />
        </button>
        <button
          type="button"
          className="inline-flex size-6 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-accent hover:text-accent-foreground"
          aria-label={t('shared.window.titleBar.maximize')}
          onClick={() => void win.toggleMaximize()}
        >
          <SquareIcon className="size-3" strokeWidth={2} />
        </button>
        <button
          type="button"
          className="inline-flex size-6 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-destructive/15 hover:text-destructive"
          aria-label={t('common.actions.close')}
          onClick={() => void win.close()}
        >
          <XIcon className="size-3.5" strokeWidth={2} />
        </button>
      </div>
    </header>
  );
}
