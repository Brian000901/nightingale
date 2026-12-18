import { ChevronDownIcon, SlidersHorizontalIcon } from 'lucide-react';
import { useState } from 'react';

import type { PlaybackControl, PlaybackOptions } from '@/bridge/playback-remote';
import { BackgroundFitSelect } from '@/features/playback/components/background-fit-select';
import { RomanizationSettings } from '@/features/playback/components/romanization-settings';
import { ChineseLyricsScriptSelect } from '@/features/playback/components/chinese-lyrics-script-select';
import { t } from '@/i18n';
import { Button } from '@/shared/components/ui/button';
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from '@/shared/components/ui/dialog';
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/shared/components/ui/select';
import { Slider } from '@/shared/components/ui/slider';

const GUIDE_MIN = 0;
const GUIDE_MAX = 100;
const GUIDE_STEP = 5;

// Toggle state reads from the label; the button itself stays secondary and small.
const TOGGLE_CLASS = 'h-9 px-3 text-xs aria-pressed:bg-accent aria-pressed:text-accent-foreground';

function ControlRow({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="grid min-w-0 gap-2">
      <span className="text-sm font-medium text-muted-foreground">{label}</span>
      {children}
    </div>
  );
}

function GuideControl({
  options,
  onControl,
}: {
  options: PlaybackOptions;
  onControl: (control: PlaybackControl) => void;
}) {
  // Radix fires on every drag pixel; the host persists on commit only. The
  // draft remembers the host value it was based on, so the next host snapshot
  // replaces it without an effect.
  const [draft, setDraft] = useState<{ percent: number; base: number } | null>(null);
  const percent =
    draft !== null && draft.base === options.guideVolume
      ? draft.percent
      : Math.round(options.guideVolume * GUIDE_MAX);

  return (
    <ControlRow label={t('playback.hud.guidePercent', { percent })}>
      <Slider
        className="py-3.5 [&_[data-slot=slider-thumb]]:size-5"
        min={GUIDE_MIN}
        max={GUIDE_MAX}
        step={GUIDE_STEP}
        value={[percent]}
        aria-label={t('remote.queue.guide')}
        onValueChange={(value) =>
          setDraft({ percent: value[0] ?? GUIDE_MIN, base: options.guideVolume })
        }
        onValueCommit={(value) =>
          onControl({ type: 'set-guide-volume', volume: (value[0] ?? GUIDE_MIN) / GUIDE_MAX })
        }
      />
    </ControlRow>
  );
}

function MicControl({
  options,
  onControl,
}: {
  options: PlaybackOptions;
  onControl: (control: PlaybackControl) => void;
}) {
  return (
    <ControlRow label={t('settings.microphone.label')}>
      <div className="flex min-w-0 flex-wrap items-center gap-2">
        <Select
          value={options.selectedMicId ?? undefined}
          onValueChange={(deviceId) => onControl({ type: 'select-mic', deviceId })}
        >
          <SelectTrigger className="h-12 min-w-0 flex-1 text-sm">
            <SelectValue placeholder={t('settings.microphone.default')} />
          </SelectTrigger>
          <SelectContent>
            <SelectGroup>
              {options.microphones.map((microphone) => (
                <SelectItem key={microphone.deviceId} value={microphone.deviceId}>
                  {microphone.label}
                </SelectItem>
              ))}
            </SelectGroup>
          </SelectContent>
        </Select>
        <Button
          variant="outline"
          className={TOGGLE_CLASS}
          aria-pressed={options.micEnabled}
          onClick={() => onControl({ type: 'toggle-mic' })}
        >
          {t(options.micEnabled ? 'playback.hud.micOff' : 'playback.hud.micOn')}
        </Button>
      </div>
    </ControlRow>
  );
}

type RemotePlaybackSettingsProps = {
  options: PlaybackOptions;
  onControl: (control: PlaybackControl) => void;
};

/**
 * Playback settings for the phone. Everything here is a request to the host's
 * playback surface, which owns the audio engine and persists the change.
 */
export function RemotePlaybackSettings({ options, onControl }: RemotePlaybackSettingsProps) {
  const [open, setOpen] = useState(false);

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button
          variant="ghost"
          className="h-11 w-full justify-between px-3 text-sm text-muted-foreground"
          aria-expanded={open}
        >
          <span className="flex items-center gap-2">
            <SlidersHorizontalIcon className="size-4" aria-hidden="true" />
            {t('remote.queue.settings')}
          </span>
          <ChevronDownIcon className="size-4 rotate-180" aria-hidden="true" />
        </Button>
      </DialogTrigger>

      {/* The room is viewport-bound, so a growing inline panel would push
          transport controls off-screen. The portal owns its own scroll area,
          with non-scrolling header and close button. */}
      <DialogContent
        showCloseButton={false}
        aria-describedby={undefined}
        className="top-[var(--titlebar-offset)] right-0 bottom-0 left-0 flex h-[calc(100dvh_-_var(--titlebar-offset))] min-h-0 max-w-none translate-x-0 translate-y-0 flex-col gap-0 overflow-hidden rounded-none p-0 ring-0 sm:max-w-none data-open:slide-in-from-bottom-full data-open:zoom-in-100 data-closed:slide-out-to-bottom-full data-closed:zoom-out-100 lg:top-[calc(50%_+_var(--titlebar-offset)/2)] lg:right-auto lg:bottom-auto lg:left-1/2 lg:h-auto lg:max-h-[calc(100dvh_-_var(--titlebar-offset)_-_2rem)] lg:max-w-lg lg:-translate-x-1/2 lg:-translate-y-1/2 lg:rounded-xl lg:ring-1 lg:data-open:slide-in-from-bottom-0 lg:data-closed:slide-out-to-bottom-0"
      >
        <DialogHeader className="shrink-0 border-b px-4 py-4">
          <DialogTitle className="flex items-center gap-2 text-lg font-semibold">
            <SlidersHorizontalIcon className="size-5" aria-hidden="true" />
            {t('remote.queue.settings')}
          </DialogTitle>
        </DialogHeader>

        <div className="grid min-h-0 flex-1 content-start grid-cols-1 gap-4 overflow-x-hidden overflow-y-auto overscroll-contain px-4 py-4">
          {options.guideAvailable ? <GuideControl options={options} onControl={onControl} /> : null}

          {options.multiplayer ? null : <MicControl options={options} onControl={onControl} />}

          <ControlRow label={t('remote.queue.monitoring')}>
            <Button
              variant="outline"
              className={TOGGLE_CLASS}
              aria-pressed={options.micMonitorEnabled}
              onClick={() => onControl({ type: 'toggle-monitoring' })}
            >
              {t(options.micMonitorEnabled ? 'playback.hud.monitorOff' : 'playback.hud.monitorOn')}
            </Button>
          </ControlRow>

          <ControlRow label={t('playback.playbackHud.theme')}>
            <Select
              value={options.themeKey}
              onValueChange={(key) => onControl({ type: 'select-theme', key })}
            >
              <SelectTrigger className="h-12 w-full min-w-0 text-sm">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectGroup>
                  {options.themes.map((theme) => (
                    <SelectItem key={theme.key} value={theme.key}>
                      {theme.label}
                    </SelectItem>
                  ))}
                </SelectGroup>
              </SelectContent>
            </Select>
          </ControlRow>

          <BackgroundFitSelect />
          <ChineseLyricsScriptSelect />
          <div className="grid gap-2 text-sm"><span>{t('settings.romanizeLyrics')}</span><RomanizationSettings /></div>

          <ControlRow label={t('playback.playbackHud.flavor')}>
            <Select
              value={options.flavorKey}
              disabled={!options.flavorAvailable}
              onValueChange={(key) => onControl({ type: 'select-flavor', key })}
            >
              <SelectTrigger className="h-12 w-full min-w-0 text-sm">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectGroup>
                  {options.flavors.map((flavor) => (
                    <SelectItem key={flavor.key} value={flavor.key}>
                      {flavor.label}
                    </SelectItem>
                  ))}
                </SelectGroup>
              </SelectContent>
            </Select>
          </ControlRow>
        </div>

        <div className="shrink-0 border-t bg-background px-4 pt-3 pb-[max(0.75rem,env(safe-area-inset-bottom))]">
          <DialogClose asChild>
            <Button variant="outline" className="h-12 w-full justify-between">
              {t('common.actions.close')}
              <ChevronDownIcon className="size-5" aria-hidden="true" />
            </Button>
          </DialogClose>
        </div>
      </DialogContent>
    </Dialog>
  );
}
