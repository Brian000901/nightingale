import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { LinkIcon, PlusIcon, SearchIcon, Trash2Icon, XIcon } from 'lucide-react';
import { useEffect, useState } from 'react';
import { toast } from 'sonner';

import {
  loadPlaybackProgress,
  requestPlaybackControl,
  type PlaybackControl,
  type PlaybackProgress,
} from '@/bridge/playback-remote';
import {
  loadPlaybackStatus,
  onPlaybackStatusChanged,
  requestPlaybackCommand,
  requestQueuePlayback,
} from '@/bridge/playback-status';
import { invoke } from '@/bridge/runtime';
import { loadSongs } from '@/bridge/songs';
import { AlbumArt } from '@/features/library/components/song/album-art';
import { QueueList } from '@/features/playback-queue/components/queue-list';
import { QueuePlaybackButtons } from '@/features/playback-queue/components/queue-playback-buttons';
import {
  useAddPlaybackQueueEntry,
  useClearPlaybackQueue,
  useMovePlaybackQueueEntry,
  usePlaybackQueueQuery,
  useRemovePlaybackQueueEntry,
} from '@/features/playback-queue/use-playback-queue';
import { MultiplayerSetupDialog } from '@/features/playback/components/dialogs/multiplayer-setup';
import { PlaybackActionButtons } from '@/features/playback/components/playback-action-buttons';
import { playbackActions } from '@/features/playback/lib/playback-actions';
import { useRemotePlayback, useRemoteTransport } from '@/features/remote/hooks/use-remote-playback';
import { RemoteBackgrounds } from '@/features/remote/remote-backgrounds';
import { RemotePlaybackSettings } from '@/features/remote/remote-playback-settings';
import { RemoteTransportBar } from '@/features/remote/remote-transport-bar';
import { t } from '@/i18n';
import { Button } from '@/shared/components/ui/button';
import { Input } from '@/shared/components/ui/input';
import { Separator } from '@/shared/components/ui/separator';
import { PLAYBACK_STATUS, SONGS } from '@/shared/query-keys';
import type { LibraryMenuFilters } from '@/types/LibraryMenuFilters';
import type { LoadSongsParams } from '@/types/LoadSongsParams';

const REMOTE_FILTERS: LibraryMenuFilters = {
  artist: null,
  album: null,
  genre: null,
  playlist: null,
  query: null,
  // Only analyzed songs can be queued, so don't offer the rest.
  status: 'analyzed',
  transcript_source: null,
  search: null,
  folder: null,
  source_id: null,
};
const PAGE_SIZE = 25;
const MIN_SEARCH_LENGTH = 1;

/**
 * The host only offers these while they apply, so the row simply mirrors the
 * published progress next to the shared playback actions.
 */
function RemoteSkipButtons({
  progress,
  disabled,
  onControl,
}: {
  progress: PlaybackProgress | undefined;
  disabled: boolean;
  onControl: (control: PlaybackControl) => void;
}) {
  const skipIntro = progress?.skipIntro === true;
  const skipOutro = progress?.skipOutro === true;

  if (!skipIntro && !skipOutro) {
    return null;
  }

  return (
    <>
      {skipIntro ? (
        <Button
          variant="outline"
          disabled={disabled}
          className="h-11 flex-1"
          onClick={() => onControl({ type: 'skip-intro' })}
        >
          {t('playback.playbackHud.skipIntro')}
        </Button>
      ) : null}
      {skipOutro ? (
        <Button
          variant="outline"
          disabled={disabled}
          className="h-11 flex-1"
          onClick={() => onControl({ type: 'skip-outro' })}
        >
          {t('playback.playbackHud.skipOutro')}
        </Button>
      ) : null}
    </>
  );
}

/**
 * Playback runs on the host, so these controls only send requests. The action
 * list is the shared one, the transport mirrors the host HUD, and the settings
 * panel edits the host's live playback state.
 */
function PlaybackControl({ entryCount }: { entryCount: number }) {
  const queryClient = useQueryClient();
  const { data: status } = useQuery({ queryKey: PLAYBACK_STATUS, queryFn: loadPlaybackStatus, refetchInterval: 5000 });
  const { progress, options } = useRemotePlayback();
  const { mutate, isLoading } = useMutation({ mutationFn: requestPlaybackCommand, onError: (error: Error) => toast.error(error.message) });
  const { mutate: sendControl } = useMutation({ mutationFn: requestPlaybackControl, onError: (error: Error) => toast.error(error.message) });
  const { mutate: startQueue, isLoading: starting } = useMutation({
    mutationFn: requestQueuePlayback,
    onError: (error: Error) => toast.error(error.message),
  });
  const { mutate: clear, isLoading: clearing } = useClearPlaybackQueue();
  const [multiplayerOpen, setMultiplayerOpen] = useState(false);
  const runControl = (control: PlaybackControl) => sendControl(control);
  const transport = useRemoteTransport(progress, (seconds) =>
    runControl({ type: 'seek', positionMs: Math.round(seconds * 1000) }),
  );

  useEffect(() => {
    let cancelled = false;
    let unlisten: (() => void) | undefined;

    void onPlaybackStatusChanged((next) => {
      queryClient.setQueryData(PLAYBACK_STATUS, next);
    }).then((fn) => {
      if (cancelled) {
        fn();
        return undefined;
      }
      unlisten = fn;
      return undefined;
    });

    return () => {
      cancelled = true;
      unlisten?.();
    };
  }, [queryClient]);

  if (status?.active !== true) {
    const disabled = starting || clearing || entryCount === 0 || status === undefined;
    return (
      <>
        <div className="flex gap-2">
          <QueuePlaybackButtons
            label={t('remote.queue.play')}
            large
            disabled={disabled}
            preparing={starting}
            entries={entryCount}
            clearing={clearing}
            onPlay={() => startQueue([])}
            onPlayMultiplayer={() => setMultiplayerOpen(true)}
            onClear={() => clear()}
          />
        </div>
        <MultiplayerSetupDialog
          open={multiplayerOpen}
          onOpenChange={setMultiplayerOpen}
          onStart={startQueue}
          queuePlayback
          remote
        />
      </>
    );
  }

  return (
    <div className="flex flex-col gap-2">
      {options === undefined || options.themeKey === '' ? null : (
        <>
          <RemotePlaybackSettings options={options} onControl={runControl} />
          <Separator className="bg-border/60" />
        </>
      )}

      <RemoteTransportBar transport={transport} />

      <Separator className="bg-border/60" />

      <PlaybackActionButtons
        actions={playbackActions(status)}
        onCommand={(command) => mutate(command)}
        open={false}
        disabled={isLoading}
        className="w-full"
        buttonClassName="h-11 flex-1"
        trailing={
          <RemoteSkipButtons progress={progress} disabled={isLoading} onControl={runControl} />
        }
      />
    </div>
  );
}

type OnlineRequest = { id: string; url: string; title: string | null; status: 'queued' | 'downloading' | 'analyzing' | 'failed'; canRemove: boolean };
const ONLINE_REQUESTS = ['online-queue-requests'];
function OnlineRequests() {
  const client = useQueryClient();
  const { data: requests = [] } = useQuery({
    queryKey: ONLINE_REQUESTS,
    queryFn: () => invoke<OnlineRequest[]>('load_online_queue_requests'),
    refetchInterval: 2000,
  });
  const remove = useMutation({
    mutationFn: (id: string) => invoke('remove_online_queue_request', { id }),
    onSuccess: () => void client.invalidateQueries({ queryKey: ONLINE_REQUESTS }),
    onError: (error: Error) => toast.error(error.message),
  });
  if (requests.length === 0) return null;
  return (
    <section className="rounded-lg border p-3">
      <h2 className="mb-2 text-sm font-medium">{t('remote.onlineQueue.pending')}</h2>
      {requests.map((request) => (
        <div key={request.id} className="flex min-w-0 items-center gap-2 border-t py-2">
          <div className="min-w-0 flex-1">
            <p className="truncate text-sm">{request.title ?? request.url}</p>
            <p className="text-xs text-muted-foreground">{t(`remote.onlineQueue.${request.status}`)}</p>
          </div>
          {request.canRemove && <Button variant="ghost" size="icon" disabled={remove.isLoading} aria-label={t('common.actions.remove')} onClick={() => remove.mutate(request.id)}><Trash2Icon /></Button>}
        </div>
      ))}
    </section>
  );
}

/** Search + add. Owns its term so typing never re-renders the queue. */
function RemoteSearch() {
  const { mutate: add, isLoading: adding } = useAddPlaybackQueueEntry();
  const [term, setTerm] = useState('');
  const queryClient = useQueryClient();
  const isLink = /^(https?:\/\/|(?:www\.)?(?:youtube\.com|youtu\.be|bilibili\.com|b23\.tv)\/)/i.test(term.trim());
  const link = useMutation({
    mutationFn: (url: string) => invoke('submit_online_queue_request', { url }),
    onSuccess: () => {
      setTerm('');
      void queryClient.invalidateQueries({ queryKey: ONLINE_REQUESTS });
      toast.success(t('remote.onlineQueue.accepted'));
    },
    onError: (error: Error) => toast.error(error.message),
  });
  const [search, setSearch] = useState('');
  const [limit, setLimit] = useState(PAGE_SIZE);
  useEffect(() => {
    const timer = setTimeout(() => {
      setSearch(term.trim());
      setLimit(PAGE_SIZE);
    }, 250);
    return () => clearTimeout(timer);
  }, [term]);
  const enabled = !isLink && search.length >= MIN_SEARCH_LENGTH;

  const { data: songs, isFetching, isPreviousData } = useQuery({
    queryKey: [...SONGS, 'remote-queue', search, limit],
    queryFn: () => {
      const params: LoadSongsParams = {
        search,
        filters: REMOTE_FILTERS,
        sort: null,
        skip: 0,
        take: limit,
      };
      return loadSongs(params);
    },
    enabled,
    // Keep the previous page on screen while the next term loads; otherwise the
    // list empties and repaints on every keystroke.
    keepPreviousData: true,
  });

  const results = songs?.processed ?? [];

  return (
    <>
      <div className="relative">
        <SearchIcon className="pointer-events-none absolute left-2 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" />
        <Input
          value={term}
          onChange={(event) => setTerm(event.target.value)}
          placeholder={t('remote.onlineQueue.searchOrLink')}
          aria-label={t('remote.onlineQueue.searchOrLink')}
          className="h-9 pr-10 pl-8 text-base"
          type="text"
          onKeyDown={(event) => { if (event.key === "Enter" && isLink && !link.isLoading) link.mutate(term.trim()); }}
          autoComplete="off"
        />
        {term === '' ? null : (
          <Button
            variant="ghost"
            size="icon-lg"
            className="absolute top-1/2 right-0 -translate-y-1/2"
            aria-label={t('remote.queue.clearSearch')}
            title={t('remote.queue.clearSearch')}
            onClick={() => setTerm('')}
          >
            <XIcon />
          </Button>
        )}
      </div>

      {isLink && <Button className="h-11 w-full" disabled={link.isLoading} onClick={() => link.mutate(term.trim())}><LinkIcon />{t('remote.onlineQueue.addLink')}</Button>}
      {enabled && term.trim() === search ? (
        <div className="max-h-[min(45dvh,24rem)] overflow-y-auto">
          {results.length === 0 ? (
            <p className="px-1 py-2 text-sm text-muted-foreground">
              {isFetching ? t('common.loading') : t('remote.queue.noResults')}
            </p>
          ) : (
            <ul className="flex flex-col">
              {results.map((song) => (
                <li key={song.file_hash}>
                  <button
                    type="button"
                    disabled={adding || isPreviousData}
                    aria-label={t('remote.queue.addLabel', { value1: song.title })}
                    onClick={() =>
                      add(
                        {
                          song,
                          tempo: song.tempo,
                          keyOffset: song.key_offset,
                          position: 'bottom',
                        },
                        { onSuccess: () => toast.success(t('remote.queue.added')) },
                      )
                    }
                    className="flex w-full items-center gap-2 rounded-md px-1 py-1 text-left transition-colors hover:bg-accent focus-visible:ring-2 focus-visible:ring-primary focus-visible:outline-none active:bg-accent disabled:pointer-events-none disabled:opacity-50"
                  >
                    <AlbumArt song={song} className="size-9 rounded-sm" />
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-sm">{song.title}</p>
                      <p className="truncate text-xs text-muted-foreground">{song.artist}</p>
                    </div>
                    <PlusIcon className="size-5 shrink-0" aria-hidden="true" />
                  </button>
                </li>
              ))}
            </ul>
          )}
          {results.length >= limit ? (
            <Button
              variant="outline"
              className="mt-2 w-full"
              onClick={() => setLimit((value) => value + PAGE_SIZE)}
              disabled={isFetching}
            >
              {t('remote.queue.more')}
            </Button>
          ) : null}
        </div>
      ) : null}
    </>
  );
}

/**
 * The phone surface. Deliberately narrow: queue, search, and a play/pause
 * request. Nothing here plays audio on the phone itself.
 */
export function useRoomSession(user: boolean) {
  return useQuery({
    queryKey: ['room-session', user],
    queryFn: async () => {
      const response = await fetch('/api/room-session', {
        headers: user ? { 'x-nightingale-surface': 'user' } : {},
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return (await response.json()) as { role: 'admin' | 'user' | null; ownerId?: string; fullHost?: boolean };
    },
    retry: false,
    refetchInterval: 15000,
  });
}

export const RemoteQueuePage = () => {
  const { data, isLoading } = useRoomSession(true);
  if (data?.role !== 'user' || !data.ownerId) {
    return <div className="mx-auto max-w-xl p-6 text-center">{isLoading ? t('common.loading') : t('remote.room.joinQr')}</div>;
  }
  return <RoomQueue ownerId={data.ownerId} />;
};

export function RoomQueue({ admin = false, ownerId, adminHeader }: {
  admin?: boolean;
  ownerId?: string;
  adminHeader?: React.ReactNode;
}) {
  const canControl = admin;
  const { data: entries = [] } = usePlaybackQueueQuery(true);
  const { mutate: move, isLoading: reordering } = useMovePlaybackQueueEntry();
  const { mutate: remove, isLoading: removing } = useRemovePlaybackQueueEntry();
  const { data: status } = useQuery({
    queryKey: PLAYBACK_STATUS, queryFn: loadPlaybackStatus, refetchInterval: 5000, enabled: !admin,
  });

  const { data: progress } = useQuery({
    queryKey: ['user-playback-progress'], queryFn: loadPlaybackProgress, refetchInterval: 2000, enabled: !admin,
  });
  const clock = (ms: number) => {
    const seconds = Math.max(0, Math.floor(ms / 1000));
    return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
  };

  return (
    <div className="mx-auto flex min-h-dvh w-full max-w-7xl flex-col overflow-x-hidden px-2 sm:px-4 lg:grid lg:h-dvh lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)] lg:grid-rows-[auto_minmax(0,1fr)] lg:gap-x-4">
      <div className="flex min-w-0 flex-col gap-3 border-b px-2 py-3 sm:px-4 lg:col-span-2">
        <header className="flex items-center justify-between gap-3">
          <h1 className="text-lg font-semibold">{admin ? t('remote.room.title') : t('remote.queue.title')}</h1>
          <span className="text-xs text-muted-foreground">
            {t('remote.queue.count', { value1: entries.length })}
          </span>
        </header>

        {adminHeader}
        {!admin && status?.active && <p className="text-sm text-muted-foreground">{status.paused ? t('remote.room.paused') : t('remote.room.playing')}{progress?.active ? ` · ${clock(progress.positionMs)} / ${clock(progress.durationMs)}` : ''}</p>}
      </div>
      <div className={`min-h-0 min-w-0 flex-1 space-y-3 overflow-y-auto px-2 py-3 sm:px-4 ${canControl ? 'lg:border-r' : 'lg:col-span-2'}`}>
        <RemoteSearch />
        {canControl ? <RemoteBackgrounds /> : null}
        <OnlineRequests />
        <QueueList
          entries={entries}
          disabled={reordering || removing}
          onMove={move}
          onRemove={remove}
          dragFromRow={canControl}
          readOnly={!canControl}
          canRemove={(entry) => canControl || (ownerId !== undefined && entry.requestedBy === ownerId)}
        />
      </div>

      {canControl ? (
        <div className="min-w-0 shrink-0 border-t px-2 py-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] sm:px-4 lg:min-h-0 lg:overflow-y-auto lg:border-t-0">
          <PlaybackControl entryCount={entries.length} />
        </div>
      ) : null}
    </div>
  );
}
