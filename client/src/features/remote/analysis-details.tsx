import { useQuery } from '@tanstack/react-query';
import { ClipboardCopyIcon } from 'lucide-react';
import { useState } from 'react';
import { toast } from 'sonner';

import { invoke } from '@/bridge/runtime';
import { providerLabel } from '@/features/library/lib/analysis-stage';
import { t, type TranslationKey } from '@/i18n';
import { Button } from '@/shared/components/ui/button';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/shared/components/ui/dialog';
import type { Song } from '@/types/Song';

import { analysisIntervals } from './analysis-performance';

type DiagnosticEvent = {
  category: string;
  name: string;
  outcome: string;
  at_seconds: number;
  data: Record<string, unknown>;
};

type Attempt = {
  song?: { title: string; artist: string; source_url: string | null };
  timestamp: number;
  status: string;
  audio_duration: number;
  total_seconds: number;
  rtf: number | null;
  language: string | null;
  transcript_source: string | null;
  lyrics_provider: string | null;
  error: string | null;
  events: DiagnosticEvent[];
  events_truncated: boolean;
};

type Diagnostics = { version: number; attempts: Attempt[] };
const human = (value: string) => value.replaceAll('_', ' ');
const seconds = (value: number) => `${value.toFixed(2)} s`;
const timestamp = (value: number) => new Date(value * 1000).toLocaleString();
const display = (value: unknown) =>
  typeof value === 'number'
    ? String(Math.round(value * 1000) / 1000)
    : typeof value === 'object'
      ? JSON.stringify(value)
      : String(value);

function statusLabel(status: string) {
  switch (status) {
    case 'ready':
      return t('library.songStatus.ready');
    case 'ready_without_lyrics':
      return t('library.songStatus.readyWithoutLyrics');
    case 'ready_instrumental':
      return `${t('library.songStatus.ready')} · ${t('analysis.result.instrumental')}`;
    case 'failed':
      return t('analysis.details.failed');
    case 'cancelled':
      return t('analysis.details.cancelled');
    default:
      return human(status);
  }
}

async function copyText(value: string) {
  if (navigator.clipboard && window.isSecureContext) {
    await navigator.clipboard.writeText(value);
    return;
  }
  // Remote LAN sessions may be served over HTTP.
  const field = document.createElement('textarea');
  field.value = value;
  field.style.position = 'fixed';
  field.style.opacity = '0';
  const container = document.querySelector('[data-analysis-details]') ?? document.body;
  container.appendChild(field);
  field.select();
  try {
    if (!document.execCommand('copy')) throw new Error(t('common.actions.retry'));
  } finally {
    field.remove();
  }
}

function EventRows({ events }: { events: DiagnosticEvent[] }) {
  if (!events.length)
    return <p className="text-xs text-muted-foreground">{t('analysis.details.noEvents')}</p>;
  return (
    <ol className="divide-y divide-border/70">
      {events.map((event, index) => (
        <li className="grid gap-1 py-2 first:pt-0 last:pb-0" key={index}>
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0 break-words text-sm font-medium">
              {human(event.name)}{' '}
              <span className="text-xs font-normal text-muted-foreground">
                · {human(event.outcome)}
              </span>
            </div>
            <span className="shrink-0 font-mono text-xs text-muted-foreground">
              +{seconds(event.at_seconds)}
            </span>
          </div>
          <dl className="grid grid-cols-[minmax(5rem,auto)_minmax(0,1fr)] gap-x-3 gap-y-0.5 text-xs">
            {Object.entries(event.data ?? {})
              .filter(([, value]) => value != null)
              .map(([key, value]) => (
                <div className="contents" key={key}>
                  <dt className="text-muted-foreground">{human(key)}</dt>
                  <dd className="min-w-0 break-words font-mono">
                    {key === 'provider' ? (
                      (providerLabel(String(value)) ?? display(value))
                    ) : Array.isArray(value) &&
                      value.some((item) => item != null && typeof item === 'object') ? (
                      <details>
                        <summary className="cursor-pointer text-muted-foreground">
                          {value.length} {t('analysis.details.samples')}
                        </summary>
                        <pre className="mt-1 max-h-64 overflow-auto whitespace-pre-wrap break-all text-[11px]">
                          {JSON.stringify(value, null, 2)}
                        </pre>
                      </details>
                    ) : (
                      display(value)
                    )}
                  </dd>
                </div>
              ))}
          </dl>
        </li>
      ))}
    </ol>
  );
}

function Section({ title, events }: { title: TranslationKey; events: DiagnosticEvent[] }) {
  return (
    <section className="min-w-0 rounded-lg border p-3">
      <h3 className="mb-3 text-sm font-semibold">{t(title)}</h3>
      <EventRows events={events} />
    </section>
  );
}

const isWarning = (event: DiagnosticEvent) =>
  event.category === 'error' ||
  [
    'error',
    'failed',
    'fallback',
    'rejected',
    'retry',
    'timeout',
    'inconclusive',
    'partial_success',
  ].includes(event.outcome);

function AttemptDetails({ attempt }: { attempt: Attempt }) {
  const events = [...attempt.events].sort((a, b) => a.at_seconds - b.at_seconds);
  const { total, intervals: performance } = analysisIntervals(events, attempt.total_seconds);
  const overview = [
    [t('analysis.details.duration'), seconds(attempt.audio_duration)],
    [t('analysis.details.seconds'), seconds(attempt.total_seconds)],
    ['RTF', attempt.rtf == null ? '—' : attempt.rtf.toFixed(3)],
    [t('analysis.details.provider'), providerLabel(attempt.lyrics_provider) ?? '—'],
    [t('analysis.details.source'), attempt.transcript_source ?? '—'],
    [t('analysis.details.language'), attempt.language ?? '—'],
  ];
  return (
    <div className="grid gap-3">
      <section className="rounded-lg border p-3">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold">{t('analysis.details.overview')}</h3>
          <span className="rounded-md bg-muted px-2 py-1 text-xs">
            {statusLabel(attempt.status)}
          </span>
        </div>
        <dl className="grid grid-cols-2 gap-2 sm:grid-cols-3">
          {overview.map(([label, value]) => (
            <div key={label} className="min-w-0 rounded-md bg-muted/50 p-2">
              <dt className="text-xs text-muted-foreground">{label}</dt>
              <dd className="break-words text-sm font-medium">{value}</dd>
            </div>
          ))}
        </dl>
        <p className="mt-2 text-xs text-muted-foreground">{t('analysis.details.scope')}</p>
        {events.some((event) => event.category === 'general') && (
          <div className="mt-3">
            <EventRows events={events.filter((event) => event.category === 'general')} />
          </div>
        )}
      </section>
      <Section
        title="analysis.details.lyrics"
        events={events.filter((event) => event.category === 'lyrics')}
      />
      <section className="min-w-0 rounded-lg border p-3">
        <h3 className="text-sm font-semibold">{t('analysis.details.performance')}</h3>
        <p className="mb-3 mt-1 text-xs text-muted-foreground">{t('analysis.details.inclusive')}</p>
        {performance.length ? (
          <div className="space-y-3">
            {performance.map(({ event, duration, start, end, kind }, index) => {
              const audio = Number(event.data.audio_seconds);
              const waiting = kind === 'wait';
              const background = kind === 'background';
              return (
                <div key={index}>
                  <div className="mb-1 flex items-baseline justify-between gap-2 text-xs">
                    <span className="min-w-0 break-words">
                      {human(event.name)}
                      {event.data.provider
                        ? ` · ${providerLabel(String(event.data.provider)) ?? display(event.data.provider)}`
                        : ''}
                      {waiting
                        ? ` · ${t('analysis.details.waiting')}`
                        : background
                          ? ` · ${t('analysis.details.background')}`
                          : ''}
                    </span>
                    <span className="shrink-0 font-mono">
                      {seconds(duration)}
                      {audio > 0 ? ` · RTF ${(duration / audio).toFixed(3)}` : ''}
                    </span>
                  </div>
                  <div
                    className="relative h-2 overflow-hidden rounded-full bg-muted"
                    title={`${seconds(start)} – ${seconds(end)}`}
                  >
                    <div
                      className={`absolute h-full rounded-full ${waiting ? 'bg-amber-500' : background ? 'bg-sky-500' : 'bg-primary'}`}
                      style={{
                        left: `${(start / total) * 100}%`,
                        width: `${((end - start) / total) * 100}%`,
                      }}
                    />
                  </div>
                  <div className="mt-0.5 flex justify-between font-mono text-[10px] text-muted-foreground">
                    <span>+{seconds(start)}</span>
                    <span>+{seconds(end)}</span>
                  </div>
                </div>
              );
            })}
          </div>
        ) : (
          <p className="text-xs text-muted-foreground">{t('analysis.details.noEvents')}</p>
        )}
      </section>
      <Section
        title="analysis.details.execution"
        events={events.filter(
          (event) =>
            !['general', 'quality', 'error'].includes(event.category) &&
            !(
              event.category === 'lyrics' &&
              ['provider_search', 'provider_lookup', 'provider_request'].includes(event.name) &&
              event.outcome !== 'selected'
            ),
        )}
      />
      <Section
        title="analysis.details.quality"
        events={events.filter((event) => event.category === 'quality')}
      />
      <section className="min-w-0 rounded-lg border p-3">
        <h3 className="mb-3 text-sm font-semibold">{t('analysis.details.errors')}</h3>
        {attempt.error && (
          <p className="mb-3 whitespace-pre-wrap break-words rounded-md bg-muted p-2 text-xs">
            {attempt.error}
          </p>
        )}
        <EventRows events={events.filter(isWarning)} />
        {attempt.events_truncated && (
          <p className="mt-2 text-xs text-muted-foreground">{t('analysis.details.truncated')}</p>
        )}
      </section>
    </div>
  );
}

export function AnalysisDetails({
  song,
  busy,
  onClose,
}: {
  song: Song;
  busy: boolean;
  onClose: () => void;
}) {
  const [selected, setSelected] = useState(0);
  const { data, isLoading, isError, refetch } = useQuery({
    queryKey: ['analysis-diagnostics', song.file_hash, busy],
    queryFn: () =>
      invoke<Diagnostics | null>('load_analysis_diagnostics', { fileHash: song.file_hash }),
    retry: false,
    refetchInterval: busy ? 3000 : false,
  });
  const attempt = data?.attempts[selected] ?? data?.attempts[0];
  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open) onClose();
      }}
    >
      <DialogContent
        data-analysis-details=""
        className="flex max-h-[90dvh] min-w-0 flex-col overflow-y-auto sm:max-w-2xl"
      >
        <DialogHeader className="pr-8">
          <DialogTitle>{t('analysis.details.title')}</DialogTitle>
          <DialogDescription className="break-words">{song.title}</DialogDescription>
        </DialogHeader>
        {busy && (
          <p role="status" className="rounded-md bg-muted p-2 text-xs">
            {t('analysis.details.busy')}
          </p>
        )}
        {isLoading ? (
          <p role="status">{t('common.loading')}</p>
        ) : isError ? (
          <Button variant="outline" onClick={() => void refetch()}>
            {t('common.actions.retry')}
          </Button>
        ) : !attempt ? (
          <p className="rounded-md border p-4 text-sm text-muted-foreground">
            {t('analysis.details.unavailable')}
          </p>
        ) : (
          <>
            <div className="flex flex-col items-stretch gap-2 sm:flex-row sm:items-end">
              <label className="grid min-w-0 flex-1 gap-1 text-xs text-muted-foreground">
                {t('analysis.details.attempt')}
                <select
                  className="h-9 min-w-0 rounded-md border bg-background px-2 text-sm text-foreground"
                  value={selected}
                  onChange={(event) => setSelected(Number(event.target.value))}
                >
                  {data?.attempts.map((value, index) => (
                    <option key={index} value={index}>
                      {timestamp(value.timestamp)} · {statusLabel(value.status)}
                    </option>
                  ))}
                </select>
              </label>
              <Button
                size="sm"
                variant="outline"
                className="self-end"
                onClick={() =>
                  void copyText(JSON.stringify(attempt, null, 2)).then(
                    () => toast.success(t('analysis.details.copied')),
                    (error) => toast.error(String(error)),
                  )
                }
              >
                <ClipboardCopyIcon />
                {t('analysis.details.copy')}
              </Button>
            </div>
            <AttemptDetails attempt={attempt} />
          </>
        )}
      </DialogContent>
    </Dialog>
  );
}
