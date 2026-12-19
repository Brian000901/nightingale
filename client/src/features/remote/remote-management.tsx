import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Settings2Icon } from 'lucide-react';
import { useState } from 'react';
import { toast } from 'sonner';

import { songsByHashes } from '@/bridge/analysis';
import { loadLyrics, saveLyrics } from '@/bridge/lyrics';
import { createProfile, deleteProfile, loadProfiles, switchProfile } from '@/bridge/profile';
import { invoke } from '@/bridge/runtime';
import { loadAnalysisQueue, loadSongs } from '@/bridge/songs';
import { AlbumArt } from '@/features/library/components/song/album-art';
import { analysisStageLabel } from '@/features/library/lib/analysis-stage';
import { RomanizationSettings } from '@/features/playback/components/romanization-settings';
import { ChineseLyricsScriptSelect } from '@/features/playback/components/chinese-lyrics-script-select';
import { autoContinueSeconds, MIN_AUTO_CONTINUE_SECONDS, MAX_AUTO_CONTINUE_SECONDS } from '@/features/playback/lib/queue-continuation';
import { useAddPlaybackQueueEntry } from '@/features/playback-queue/use-playback-queue';
import { useQueueRequestCooldown } from '@/features/playback-queue/use-queue-request-cooldown';
import { QueueCooldownNotice } from '@/features/sources/components/online-search';
import { ALIGN_BACKENDS, ASR_MODEL, SEPARATORS, LYRICS_HORIZONTAL_POSITIONS, LYRICS_VERTICAL_POSITIONS } from '@/features/settings/components/constants';
import { t, type TranslationKey } from '@/i18n';
import { Button } from '@/shared/components/ui/button';
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription } from '@/shared/components/ui/dialog';
import { Input } from '@/shared/components/ui/input';
import { ANALYSIS_QUEUE, MENU, PROFILES, SONGS, SONGS_META } from '@/shared/query-keys';
import type { Song } from '@/types/Song';

const SETTINGS = ['remote-admin-settings'];
type Setting = string | number | boolean;
type Settings = Record<string, Setting>;
const selectClass = 'h-10 w-full min-w-0 rounded-md border border-input bg-background px-2 text-sm';

function SettingsPanel() {
  const client = useQueryClient();
  const { data, isError, refetch } = useQuery({
    queryKey: SETTINGS,
    queryFn: () => invoke<Settings>('load_remote_admin_settings'),
    refetchInterval: 4000,
    retry: false,
  });
  const mutation = useMutation({
    mutationFn: (patch: Settings) => invoke<Settings>('patch_remote_admin_settings', { patch }),
    onSuccess: (next) => { client.setQueryData(SETTINGS, next); toast.success(t('remote.manage.saved')); },
    onError: (error: Error) => toast.error(error.message),
  });
  const set = (key: string, value: Setting) => mutation.mutate({ [key]: value });
  if (!data) return isError ? <Button onClick={() => void refetch()}>{t('common.actions.retry')}</Button> : <p>{t('common.loading')}</p>;
  const field = (key: string, label: TranslationKey, options: { value: string; label: string }[]) =>
    <label className="grid min-w-0 gap-1 text-sm" key={key}>
      {t(label)}
      <select className={selectClass} value={String(data[key])} disabled={mutation.isLoading} onChange={(event) => set(key, event.target.value)}>
        {options.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
      </select>
    </label>;
  const options = (items: { value: string; label: TranslationKey }[]) => items.map(({ value, label }) => ({ value, label: t(label) }));
  const toggle = (key: string, label: TranslationKey) => <label key={key} className="flex items-center justify-between gap-2 rounded-md border p-3 text-sm">
    {t(label)}
    <input type="checkbox" className="size-5 accent-primary" checked={data[key] === true} disabled={mutation.isLoading} onChange={(event) => set(key, event.target.checked)} />
  </label>;
  return <div className="grid gap-4">
    <h3 className="font-medium">{t('settings.constants.playback')}</h3>
    <div className="grid gap-3 sm:grid-cols-2">
      <NumberField key="master_volume" label={t('settings.masterVolume')} value={Number(data.master_volume)} min={0} max={1} step={0.05} scale={100} suffix="%" disabled={mutation.isLoading} onSave={(value) => set('master_volume', value)} />
      <NumberField label={t('settings.microphoneSettings.micMonitorGain')} value={Number(data.mic_monitor_gain)} min={0} max={2} step={0.05} scale={100} suffix="%" disabled={mutation.isLoading} onSave={(value) => set('mic_monitor_gain', value)} />
      <NumberField label={t('settings.micLatencyField.micLatencyCompensation')} value={Number(data.mic_latency_compensation_sec)} min={0} max={0.5} step={0.005} scale={1000} suffix="ms" disabled={mutation.isLoading} onSave={(value) => set('mic_latency_compensation_sec', value)} />
      {field('lyrics_vertical_position', 'settings.lyricsVerticalPosition', options(LYRICS_VERTICAL_POSITIONS))}
      {field('lyrics_horizontal_position', 'settings.lyricsHorizontalPosition', options(LYRICS_HORIZONTAL_POSITIONS))}
      <div className="grid min-w-0 gap-1 text-sm"><span>{t('settings.romanizeLyrics')}</span><RomanizationSettings /></div>
      <ChineseLyricsScriptSelect />
      {toggle('auto_continue_queue', 'playback.dialogs.result.autoContinue')}
      <NumberField label={t('settings.autoContinueDelay')} value={autoContinueSeconds(data.auto_continue_delay_secs)} min={MIN_AUTO_CONTINUE_SECONDS} max={MAX_AUTO_CONTINUE_SECONDS} step={1} suffix="s" disabled={mutation.isLoading} onSave={(value) => set('auto_continue_delay_secs', value)} />
    </div>
    <h3 className="font-medium">{t('settings.constants.analysis')}</h3>
    <div className="grid gap-3 sm:grid-cols-2">
      {field('separator', 'settings.vocalSeparator', options(SEPARATORS))}
      <div className="grid min-w-0 gap-1 text-sm">
        <span>{t('settings.transcriptionModel')}</span>
        <div className="rounded-md border border-input px-3 py-2">{ASR_MODEL}</div>
      </div>
      {field('align_backend', 'settings.alignmentModel', options(ALIGN_BACKENDS))}
      <NumberField label={t('settings.vocalDetectionSensitivity')} value={Number(data.vocal_detection_threshold_pct)} min={0} max={0.6} step={0.01} scale={100} suffix="%" disabled={mutation.isLoading} onSave={(value) => set('vocal_detection_threshold_pct', value)} />
      {toggle('auto_analyze', 'settings.autoAnalyze')}
    </div>
  </div>;
}

function NumberField({ label, value, min, max, step, scale = 1, suffix = '', disabled, onSave }: {
  label: string; value: number; min: number; max: number; step: number; scale?: number; suffix?: string; disabled: boolean; onSave: (value: number) => void;
}) {
  const [draft, setDraft] = useState<{ base: number; value: number }>();
  const display = draft?.base === value ? draft.value : value;
  return <label className="grid gap-1 text-sm">
    <span className="flex justify-between gap-2"><span>{label}</span><span>{Math.round(display * scale)}{suffix}</span></span>
    <input type="range" className="w-full accent-primary" min={min} max={max} step={step} value={display} disabled={disabled}
      onChange={(event) => setDraft({ base: value, value: Number(event.target.value) })}
      onPointerUp={(event) => onSave(Number(event.currentTarget.value))}
      onKeyUp={(event) => { if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End', 'PageUp', 'PageDown'].includes(event.key)) onSave(Number(event.currentTarget.value)); }}
      onBlur={() => { if (display !== value && !disabled) onSave(display); }}
    />
  </label>;
}

const FILTERS = { artist: null, album: null, genre: null, playlist: null, query: null, status: null, transcript_source: null, search: null, folder: null, source_id: null };
type AnalysisCommand = 'enqueue' | 'cancel_analysis' | 'reanalyze_full' | 'reanalyze_transcript' | 'realign' | 'refresh_metadata' | 'delete_song_cache' | 'reanalyze_force_transcribe';

function LibraryPanel() {
  const client = useQueryClient();
  const [term, setTerm] = useState('');
  const [search, setSearch] = useState('');
  const [filter, setFilter] = useState('all');
  const [page, setPage] = useState(0);
  const [selected, setSelected] = useState<string>();
  const [editing, setEditing] = useState<{ song: Song; text: string }>();
  const { data, isFetching, isError, refetch } = useQuery({
    queryKey: [...SONGS, 'admin-library', search, filter, page],
    queryFn: () => loadSongs({ search: search || null, filters: { ...FILTERS, status: filter === 'all' ? null : filter }, sort: null, skip: page * 20, take: 20 }),
    refetchInterval: 3000,
    retry: false,
  });
  const { data: queue } = useQuery({ queryKey: ANALYSIS_QUEUE, queryFn: loadAnalysisQueue, refetchInterval: 2000 });
  const { mutateAsync: add, isLoading: adding } = useAddPlaybackQueueEntry();
  const requestCooldown = useQueueRequestCooldown(() => { setTerm(''); setSearch(''); setPage(0); setSelected(undefined); });
  const queueSong = (song: Song) => {
    if (!requestCooldown.begin()) return;
    void add({ song, tempo: song.tempo, keyOffset: song.key_offset, position: 'bottom' }).then(
      () => { requestCooldown.finish(true); toast.success(t('remote.queue.added')); },
      () => requestCooldown.finish(false),
    );
  };
  const refresh = () => {
    for (const queryKey of [SONGS, SONGS_META, ANALYSIS_QUEUE, MENU]) void client.invalidateQueries({ queryKey });
  };
  const command = useMutation({
    mutationFn: ({ name, song }: { name: AnalysisCommand | 'trigger_scan'; song?: Song }) => invoke(name, song ? { target: songsByHashes([song.file_hash]) } : {}),
    onSuccess: () => { refresh(); toast.success(t('remote.manage.requested')); },
    onError: (error: Error) => toast.error(error.message),
  });
  const lyrics = useMutation({
    mutationFn: async (song: Song) => ({ song, text: (await loadLyrics(song.file_hash))?.lines.join('\n') ?? '' }),
    onSuccess: setEditing,
    onError: (error: Error) => toast.error(error.message),
  });
  const save = useMutation({
    mutationFn: (value: NonNullable<typeof editing>) => saveLyrics(value.song.file_hash, value.text.split(/\r?\n/)),
    onSuccess: () => { setEditing(undefined); refresh(); toast.success(t('remote.manage.saved')); },
    onError: (error: Error) => toast.error(error.message),
  });
  const run = (name: AnalysisCommand, song: Song, confirm = false) => {
    if (!confirm || window.confirm(t('remote.manage.confirm', { title: song.title }))) command.mutate({ name, song });
  };
  if (editing) return <div className="grid gap-3">
    <h3 className="font-medium">{editing.song.title}</h3>
    <textarea className="min-h-60 w-full rounded-md border bg-background p-2" value={editing.text} onChange={(event) => setEditing({ ...editing, text: event.target.value })} aria-label={t('lyrics.main.editLyrics')} />
    <div className="flex gap-2">
      <Button variant="outline" disabled={save.isLoading} onClick={() => setEditing(undefined)}>{t('common.actions.cancel')}</Button>
      <Button disabled={save.isLoading || !editing.text.trim()} onClick={() => save.mutate(editing)}>{t('lyrics.actions.saveAndRealign')}</Button>
    </div>
  </div>;
  return <div className="grid gap-3">
    <form className="flex gap-2" onSubmit={(event) => { event.preventDefault(); setSearch(term.trim()); setPage(0); }}>
      <Input value={term} disabled={requestCooldown.submitting} onChange={(event) => setTerm(event.target.value)} placeholder={t('library.libraryToolbar.searchSongs')} aria-label={t('library.libraryToolbar.searchSongs')} />
      <Button type="submit">{t('onlineSearch.submit')}</Button>
    </form>
    <QueueCooldownNotice seconds={requestCooldown.seconds} />
    <div className="flex gap-2">
      <select aria-label={t('library.libraryToolbar.filterByAnalysisStatus')} className={selectClass} value={filter} onChange={(event) => { setFilter(event.target.value); setPage(0); }}>
        {(['all', 'not_analyzed', 'queued', 'analyzing', 'analyzed', 'failed'] as const).map((value) => <option key={value} value={value}>{t(value === 'all' ? 'library.libraryToolbar.allStatuses' : value === 'not_analyzed' ? 'library.libraryToolbar.notAnalyzed' : `library.libraryToolbar.${value}`)}</option>)}
      </select>
      <Button variant="outline" disabled={command.isLoading} onClick={() => command.mutate({ name: 'trigger_scan' })}>{t('remote.manage.rescan')}</Button>
    </div>
    {isError && <Button variant="outline" onClick={() => void refetch()}>{t('common.actions.retry')}</Button>}
    {!data && isFetching && <p>{t('common.loading')}</p>}
    {data?.processed.length === 0 && <p className="text-sm text-muted-foreground">{t('remote.queue.noResults')}</p>}
    {data?.processed.map((song) => {
      const key = `${song.source_id ?? ''}:${song.file_hash}`;
      const status = queue?.entries[song.file_hash];
      const busy = status === 'Queued' || (typeof status === 'object' && 'Analyzing' in status);
      const statusText = status === 'Queued' ? t('library.libraryToolbar.queued') : typeof status === 'object' && 'Analyzing' in status ? analysisStageLabel(status.Analyzing) : typeof status === 'object' && 'Failed' in status ? t('library.libraryToolbar.failed') : song.is_analyzed && song.lyrics_error ? t('library.songStatus.readyWithoutLyrics') : t(song.is_analyzed ? 'library.libraryToolbar.analyzed' : 'library.libraryToolbar.notAnalyzed');
      return <section key={key} className="rounded-md border p-2">
        <button className="flex w-full min-w-0 items-center gap-2 text-left" type="button" onClick={() => setSelected(selected === key ? undefined : key)} aria-expanded={selected === key}>
          <AlbumArt song={song} className="size-10 rounded-sm" />
          <span className="min-w-0 flex-1"><span className="block truncate font-medium">{song.title}</span><span className="block truncate text-xs text-muted-foreground">{song.artist} · {statusText}</span></span>
          <span className="text-sm text-primary">{t('common.actions.label')}</span>
        </button>
        {selected === key && <div className="mt-2 flex flex-wrap gap-2">
          {song.is_analyzed && !busy && song.lyrics_error && <details className="w-full text-xs">
            <summary className="cursor-pointer text-muted-foreground">{t('library.songStatus.lyricsFailureTitle')}</summary>
            <pre className="mt-1 max-h-32 overflow-auto whitespace-pre-wrap break-words">{song.lyrics_error}</pre>
          </details>}
          {song.is_analyzed && !busy && <Button size="sm" disabled={adding || requestCooldown.blocked} onClick={() => queueSong(song)}>{t('onlineSearch.queue')}</Button>}
          {busy ? <Button size="sm" variant="outline" disabled={command.isLoading} onClick={() => run('cancel_analysis', song)}>{t('library.songDetails.songActions.cancelAnalysis')}</Button>
            : <>
              <Button size="sm" variant="outline" disabled={command.isLoading} onClick={() => run(song.is_analyzed ? 'reanalyze_full' : 'enqueue', song, song.is_analyzed)}>{t(song.is_analyzed ? 'library.songDetails.songActions.fullReanalysis' : 'library.songDetails.songActions.analyzeSong')}</Button>
              {song.is_analyzed && song.transcript_source !== 'Usdx' && <>
                <Button size="sm" variant="outline" disabled={command.isLoading} onClick={() => run('realign', song)}>{t('library.songDetails.songActions.realign')}</Button>
                <Button size="sm" variant="outline" disabled={command.isLoading} onClick={() => run('reanalyze_transcript', song)}>{t('library.songDetails.songActions.refetchLyricsAlign')}</Button>
                <Button size="sm" variant="outline" disabled={command.isLoading} onClick={() => run('reanalyze_force_transcribe', song)}>{t('library.songDetails.songActions.forceTranscribe')}</Button>
              </>}
              {song.transcript_source !== 'Usdx' && song.transcript_source !== 'Lrc' && <Button size="sm" variant="outline" disabled={lyrics.isLoading || command.isLoading} onClick={() => lyrics.mutate(song)}>{t('lyrics.main.editLyrics')}</Button>}
              <Button size="sm" variant="outline" disabled={command.isLoading} onClick={() => run('refresh_metadata', song)}>{t('library.songDetails.songActions.refreshMetadata')}</Button>
              {song.is_analyzed && <Button size="sm" variant="outline" className="text-destructive" disabled={command.isLoading} onClick={() => run('delete_song_cache', song, true)}>{t('library.songDetails.songActions.deleteCache')}</Button>}
            </>}
        </div>}
      </section>;
    })}
    <div className="flex items-center justify-between gap-2">
      <Button variant="outline" disabled={page === 0 || isFetching} onClick={() => setPage(page - 1)}>{t('common.actions.back')}</Button>
      <span className="text-sm">{page + 1}</span>
      <Button variant="outline" disabled={!data || data.processed.length < 20 || isFetching} onClick={() => setPage(page + 1)}>{t('remote.queue.more')}</Button>
    </div>
  </div>;
}

function ProfilesPanel() {
  const client = useQueryClient();
  const [name, setName] = useState('');
  const { data, isError, refetch } = useQuery({ queryKey: PROFILES, queryFn: loadProfiles, refetchInterval: 5000 });
  const mutation = useMutation({
    mutationFn: ({ action, profile }: { action: 'create' | 'switch' | 'delete'; profile: string }) => (action === 'create' ? createProfile(profile) : action === 'switch' ? switchProfile(profile) : deleteProfile(profile)),
    onSuccess: () => { setName(''); void client.invalidateQueries({ queryKey: PROFILES }); toast.success(t('remote.manage.saved')); },
    onError: (error: Error) => toast.error(error.message),
  });
  return <div className="grid gap-3">
    <form className="flex gap-2" onSubmit={(event) => { event.preventDefault(); if (name.trim()) mutation.mutate({ action: 'create', profile: name.trim() }); }}>
      <Input value={name} maxLength={80} onChange={(event) => setName(event.target.value)} placeholder={t('profiles.create.name')} aria-label={t('profiles.create.name')} />
      <Button type="submit" disabled={mutation.isLoading || !name.trim()}>{t('profiles.create.create')}</Button>
    </form>
    {isError && <Button onClick={() => void refetch()}>{t('common.actions.retry')}</Button>}
    {data?.profiles.map((profile) => <div className="flex min-w-0 items-center gap-2 rounded-md border p-2" key={profile}>
      <span className="min-w-0 flex-1 truncate">{profile}</span>
      <Button size="sm" variant="outline" disabled={mutation.isLoading || profile === data.active} onClick={() => mutation.mutate({ action: 'switch', profile })}>{profile === data.active ? t('remote.manage.active') : t('profiles.select.select')}</Button>
      <Button size="sm" variant="outline" className="text-destructive" disabled={mutation.isLoading} onClick={() => { if (window.confirm(t('remote.manage.confirm', { title: profile }))) mutation.mutate({ action: 'delete', profile }); }}>{t('common.actions.delete')}</Button>
    </div>)}
  </div>;
}

export function RemoteManagement() {
  const [open, setOpen] = useState(false);
  const [tab, setTab] = useState<'library' | 'settings' | 'profiles'>('library');
  return <>
    <Button variant="outline" className="flex-1" onClick={() => setOpen(true)}><Settings2Icon />{t('remote.manage.title')}</Button>
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogContent className="flex max-h-[88dvh] min-w-0 flex-col overflow-y-auto sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle>{t('remote.manage.title')}</DialogTitle>
          <DialogDescription>{t('remote.manage.description')}</DialogDescription>
        </DialogHeader>
        <div className="grid grid-cols-3 gap-1">
          {(['library', 'settings', 'profiles'] as const).map((value) => <Button key={value} variant={tab === value ? 'default' : 'outline'} onClick={() => setTab(value)} aria-pressed={tab === value}>{t(`remote.manage.${value}`)}</Button>)}
        </div>
        {tab === 'library' ? <LibraryPanel /> : tab === 'settings' ? <SettingsPanel /> : <ProfilesPanel />}
      </DialogContent>
    </Dialog>
  </>;
}
