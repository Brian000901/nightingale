import { windowImmersive } from '@/bridge/window';

import { invoke, isTauri } from './runtime';

export const FULLSCREEN_CHANGE_EVENT = 'nightingale:fullscreen-change';

// Native fullscreen changes settle asynchronously, especially during video playback.
const delay = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

export const syncFullscreenViewport = async (): Promise<void> => {
  if (!isTauri) {
    return;
  }
  await invoke<void>('sync_window_viewport', {
    viewportWidth: window.innerWidth,
    viewportHeight: window.innerHeight,
    scale: window.devicePixelRatio,
  });
};

export const isFullScreen = (): Promise<boolean> => {
  if (!isTauri) {
    return Promise.resolve(typeof document !== 'undefined' && document.fullscreenElement !== null);
  }
  return windowImmersive();
};

export const setFullScreen = async (next: boolean): Promise<void> => {
  if (!isTauri) {
    if (typeof document === 'undefined') {
      return;
    }
    if (next) {
      try {
        await document.documentElement.requestFullscreen();
      } catch {
        // User-gesture or permissions can deny; the UI tolerates a stale flag.
      }
    } else if (document.fullscreenElement !== null) {
      try {
        await document.exitFullscreen();
      } catch {
        // Same as above.
      }
    }
    window.dispatchEvent(new CustomEvent(FULLSCREEN_CHANGE_EVENT, { detail: document.fullscreenElement !== null }));
    return;
  }
  await invoke<void>('set_window_fullscreen', { fullscreen: next });
  await delay(100);
  await syncFullscreenViewport().catch(console.warn);
  await delay(150);
  await syncFullscreenViewport().catch(console.warn);
  const actual = await isFullScreen();
  window.dispatchEvent(new CustomEvent(FULLSCREEN_CHANGE_EVENT, { detail: actual }));
};
