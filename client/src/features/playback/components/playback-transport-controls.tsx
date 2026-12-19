import {
  PauseIcon,
  PlayIcon,
  RotateCcwIcon,
  RotateCwIcon,
  SkipForwardIcon,
  type LucideIcon,
} from 'lucide-react';
import { useCallback, useEffect, useRef } from 'react';

import { usePlaybackTransportActions } from '@/features/playback/providers';
import { t } from '@/i18n';
import { cn } from '@/shared/utils/cn';
import { formatSeconds } from '@/shared/utils/format-duration';

const isSeekKey = (key: string) =>
  ['ArrowLeft', 'ArrowRight', 'Home', 'End', 'PageUp', 'PageDown'].includes(key);

type TransportButtonProps = {
  icon: LucideIcon;
  label: string;
  disabled?: boolean;
  onClick: () => void;
};

function TransportButton({
  icon: Icon,
  label,
  disabled = false,
  onClick,
}: TransportButtonProps) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      disabled={disabled}
      onClick={onClick}
      className="pointer-events-auto flex size-[28px] items-center justify-center text-white/55 transition-colors hover:text-[#f3ead7] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#f3ead7] disabled:cursor-not-allowed disabled:opacity-20 [@media(any-pointer:coarse)]:size-[44px]"
    >
      <Icon
        className="size-[16px] [@media(any-pointer:coarse)]:size-[22px]"
        aria-hidden="true"
        strokeWidth={1.75}
      />
    </button>
  );
}

export type TransportControlsProps = {
  duration: number;
  subscribe: (fn: (time: number) => void) => () => void;
  getCurrentTime: () => number;
  seek: (seconds: number) => void;
  onNextSong?: () => void;
  playToggle?: { paused: boolean; onToggle: () => void };
  className?: string;
};

/**
 * The seek slider and its buttons. Presentation only: the playback HUD binds it
 * to the local audio engine, the phone binds it to the host's published clock.
 */
export function TransportControls({
  duration,
  subscribe,
  getCurrentTime,
  seek,
  onNextSong,
  playToggle,
  className,
}: TransportControlsProps) {
  const timerRef = useRef<HTMLParagraphElement>(null);
  const sliderRef = useRef<HTMLInputElement>(null);
  const draggingRef = useRef(false);

  const updateTime = useCallback(
    (time: number) => {
      const clamped = Math.max(0, Math.min(duration, time));
      if (!draggingRef.current) {
        if (sliderRef.current) {
          sliderRef.current.value = String(clamped);
        }
        if (timerRef.current) {
          timerRef.current.textContent = `${formatSeconds(clamped)} / ${formatSeconds(duration)}`;
        }
      }
    },
    [duration],
  );

  useEffect(() => {
    updateTime(getCurrentTime());
    return subscribe(updateTime);
  }, [getCurrentTime, subscribe, updateTime]);

  const previewSeek = useCallback(() => {
    const value = Number(sliderRef.current?.value ?? 0);
    draggingRef.current = true;
    if (timerRef.current) {
      timerRef.current.textContent = `${formatSeconds(value)} / ${formatSeconds(duration)}`;
    }
  }, [duration]);

  const commitSeek = useCallback(() => {
    draggingRef.current = false;
    seek(Math.max(0, Math.min(duration, Number(sliderRef.current?.value ?? 0))));
  }, [duration, seek]);

  const seekRelative = (seconds: number) =>
    seek(Math.max(0, Math.min(duration, getCurrentTime() + seconds)));

  return (
    <div
      className={cn('mt-1.5 w-full max-w-[340px]', className)}
      aria-label={t('playback.playbackTransportControls.playbackPosition')}
    >
      <div className="flex min-h-[28px] flex-wrap items-center justify-between gap-3 [@media(any-pointer:coarse)]:min-h-[44px]">
        <p ref={timerRef} className="whitespace-nowrap text-[16px] text-white/60 tabular-nums">
          0:00 / {formatSeconds(duration)}
        </p>
        <div className="flex shrink-0 items-center gap-0.5">
          {playToggle && (
            <TransportButton
              icon={playToggle.paused ? PlayIcon : PauseIcon}
              label={t(playToggle.paused ? 'common.actions.play' : 'common.actions.pause')}
              onClick={playToggle.onToggle}
            />
          )}
          <TransportButton
            icon={RotateCcwIcon}
            label={t('playback.playbackTransportControls.jump1SecondBack')}
            onClick={() => seekRelative(-1)}
          />
          <TransportButton
            icon={RotateCwIcon}
            label={t('playback.playbackTransportControls.jump1SecondForward')}
            onClick={() => seekRelative(1)}
          />
          <TransportButton
            icon={SkipForwardIcon}
            label={t('playback.result.nextSong')}
            disabled={onNextSong === undefined}
            onClick={() => onNextSong?.()}
          />
        </div>
      </div>
      <input
        ref={sliderRef}
        type="range"
        min={0}
        max={duration}
        step={0.1}
        defaultValue={0}
        aria-label={t('playback.playbackTransportControls.seekThroughTrack')}
        onInput={previewSeek}
        onPointerUp={commitSeek}
        onPointerCancel={commitSeek}
        onKeyDown={(event) => {
          if (isSeekKey(event.key)) {
            draggingRef.current = true;
          }
        }}
        onKeyUp={(event) => isSeekKey(event.key) && commitSeek()}
        onBlur={() => draggingRef.current && commitSeek()}
        className="seek-slider block h-[14px] w-full cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#f3ead7] [@media(any-pointer:coarse)]:h-[24px]"
      />
    </div>
  );
}

/** Binds the transport controls to the playback surface's own audio engine. */
export function PlaybackTransportControls({
  duration,
  onNextSong,
  paused,
  onTogglePlay,
}: {
  duration: number;
  onNextSong?: () => void;
  paused: boolean;
  onTogglePlay: () => void;
}) {
  const { subscribe, getCurrentTime, seek } = usePlaybackTransportActions();
  return (
    <TransportControls
      duration={duration}
      subscribe={subscribe}
      getCurrentTime={getCurrentTime}
      seek={seek}
      onNextSong={onNextSong}
      playToggle={{ paused, onToggle: onTogglePlay }}
    />
  );
}
