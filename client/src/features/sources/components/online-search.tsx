import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { LinkIcon, PlusIcon, SearchIcon } from 'lucide-react';
import prettyBytes from 'pretty-bytes';
import { useEffect, useState } from 'react';
import { toast } from 'sonner';

import { importOnlineSong, listenOnlineImportProgress } from '@/bridge/online-import';
import { invoke } from '@/bridge/runtime';
import { t } from '@/i18n';
import { Button } from '@/shared/components/ui/button';
import { Input } from '@/shared/components/ui/input';
import { Progress } from '@/shared/components/ui/progress';
import { MENU, SONGS, SONGS_META, ANALYSIS_QUEUE } from '@/shared/query-keys';
import type { OnlineImportProgress } from '@/types/OnlineImportProgress';

export type SearchSource = 'library' | 'youtube' | 'bilibili';
export type SearchPlatform = Exclude<SearchSource, 'library'>;
type Result = { url: string; title: string; artist: string; duration_secs: number | null };
export const ONLINE_REQUESTS = ['online-queue-requests'];

export const isVideoLink = (value: string) =>
  /^(https?:\/\/|(?:www\.)?(?:youtube\.com|youtu\.be|bilibili\.com|b23\.tv)\/)/i.test(value.trim());
export const normalizeVideoLink = (value: string) =>
  /^https?:\/\//i.test(value.trim()) ? value.trim() : `https://${value.trim()}`;

export function SearchSourcePicker({ source, onChange, library = true }: {
  source: SearchSource;
  onChange: (source: SearchSource) => void;
  library?: boolean;
}) {
  return (
    <select
      className="h-9 min-w-0 rounded-md border border-input bg-background px-2 text-sm"
      aria-label={t('onlineSearch.source')}
      value={source}
      onChange={(event) => {
        const value = event.target.value;
        if (value === 'library' || value === 'youtube' || value === 'bilibili') onChange(value);
      }}
    >
      {library && <option value="library">{t('onlineSearch.library')}</option>}
      <option value="youtube">YouTube</option>
      <option value="bilibili">Bilibili</option>
    </select>
  );
}

/** Queue is the default everywhere; importing permanently is an explicit choice. */
export function OnlineQueueModePicker({ importOnly, onChange }: {
  importOnly: boolean;
  onChange: (value: boolean) => void;
}) {
  return <div className="flex gap-2">
    <Button size="sm" variant={!importOnly ? 'default' : 'outline'} aria-pressed={!importOnly} onClick={() => onChange(false)}>{t('onlineSearch.queue')}</Button>
    <Button size="sm" variant={importOnly ? 'default' : 'outline'} aria-pressed={importOnly} onClick={() => onChange(true)}>{t('onlineSearch.import')}</Button>
  </div>;
}

export function OnlineSearchResults({ platform, query, url, queue }: {
  platform: SearchPlatform;
  query: string;
  url?: string;
  queue: boolean;
}) {
  const client = useQueryClient();
  const [accepted, setAccepted] = useState<string[]>([]);
  const [importProgress, setImportProgress] = useState<OnlineImportProgress | null>(null);
  const results = useQuery({
    queryKey: ['online-search', platform, query],
    queryFn: () => invoke<Result[]>('search_online_videos', { platform, query }),
    enabled: !url && query.length > 0,
    retry: false,
    staleTime: 60_000,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
  });
  const submit = useMutation({
    mutationFn: async ({ link, instrumental = false }: { link: string; instrumental?: boolean }) => {
      if (!queue && !instrumental) setImportProgress(null);
      if (queue || instrumental) await invoke('submit_online_queue_request', { url: link, instrumental });
      else await importOnlineSong(link, true);
      return { link, instrumental };
    },
    onSuccess: ({ link, instrumental }) => {
      if (!queue && !instrumental) {
        setImportProgress(null);
        setAccepted((previous) => [...previous, link]);
      }
      if (queue || instrumental) {
        void client.invalidateQueries({ queryKey: ONLINE_REQUESTS });
        toast.success(t('remote.onlineQueue.accepted'));
      } else {
        for (const queryKey of [SONGS, SONGS_META, MENU, ANALYSIS_QUEUE]) {
          void client.invalidateQueries({ queryKey });
        }
        toast.success(t('onlineSearch.imported'));
      }
    },
    onError: (error: Error) => {
      setImportProgress(null);
      toast.error(error.message);
    },
  });
  useEffect(() => {
    if (queue === true || !submit.isLoading) {
      return undefined;
    }
    let active = true;
    let unlisten: (() => void) | undefined;
    void listenOnlineImportProgress((event) => {
      if (active) setImportProgress(event);
    })
      .then((fn) => {
        if (active) unlisten = fn;
        else fn();
        return undefined;
      })
      .catch(() => {});
    return () => {
      active = false;
      unlisten?.();
    };
  }, [queue, submit.isLoading]);
  const action = t(queue === true ? 'onlineSearch.queue' : 'onlineSearch.import');
  const progressBanner = queue !== true && submit.isLoading ? (() => {
    const percent = importProgress?.percent ?? null;
    const parts: string[] = [];
    const downloaded = importProgress?.downloaded_bytes ?? null;
    const total = importProgress?.total_bytes ?? null;
    if (downloaded !== null && total !== null && total > 0) {
      parts.push(`${prettyBytes(downloaded)} / ${prettyBytes(total)}`);
    } else if (downloaded !== null && downloaded > 0) {
      parts.push(prettyBytes(downloaded));
    }
    if (importProgress?.speed !== undefined && importProgress.speed !== '') parts.push(importProgress.speed);
    if (importProgress?.eta !== undefined && importProgress.eta !== '') parts.push(`ETA ${importProgress.eta}`);
    return (
      <div className="flex flex-col gap-1.5 rounded-md border bg-muted/40 p-2.5 text-xs">
        <div className="flex items-center justify-between gap-2">
          <span className="truncate font-medium">{importProgress?.message ?? t('onlineImport.starting')}</span>
          {percent !== null && (
            <span className="shrink-0 tabular-nums text-muted-foreground">
              {percent >= 100 ? '100%' : `${Math.min(100, Math.max(0, percent)).toFixed(1)}%`}
            </span>
          )}
        </div>
        <Progress value={percent} className="h-1.5" />
        {parts.length > 0 && (
          <p className="text-right text-[11px] tabular-nums text-muted-foreground">{parts.join(' · ')}</p>
        )}
      </div>
    );
  })() : null;
  if (url) {
    const link = normalizeVideoLink(url);
    return (
      <div className="space-y-2">
        <div className="flex gap-2">
          <Button className="min-w-0 flex-1" disabled={submit.isLoading || accepted.includes(link)} onClick={() => submit.mutate({ link })}>
            <LinkIcon />{accepted.includes(link) ? t('onlineSearch.added') : submit.isLoading ? t('common.loading') : action}
          </Button>
          <Button variant="outline" disabled={submit.isLoading} title={t('onlineSearch.instrumentalHint')} onClick={() => submit.mutate({ link, instrumental: true })}>{t('onlineSearch.instrumental')}</Button>
        </div>
        {progressBanner}
      </div>
    );
  }
  if (!query) return <p className="text-sm text-muted-foreground">{t('onlineSearch.enterQuery')}</p>;
  if (results.isFetching && !results.data) return <p role="status" className="py-2 text-sm">{t('onlineSearch.searching')}</p>;
  if (results.isError) return <div role="alert" className="grid gap-2">
    <p className="text-sm text-destructive">{t('onlineSearch.failed')}</p>
    <Button variant="outline" onClick={() => void results.refetch()}>{t('remote.background.retry')}</Button>
  </div>;
  const items = results.data ?? [];
  if (!items.length) return <p className="text-sm text-muted-foreground">{t('remote.queue.noResults')}</p>;
  return (
    <div className="min-h-0 space-y-2">
      {progressBanner}
      <ul className="min-h-0 space-y-1 overflow-y-auto">
      {items.map((item) => {
        const duration = item.duration_secs === null ? '' : `${Math.floor(item.duration_secs / 60)}:${String(Math.floor(item.duration_secs % 60)).padStart(2, '0')}`;
        const done = accepted.includes(item.url);
        return <li key={item.url} className="flex min-w-0 items-center gap-2 rounded-md border p-2">
          <div className="min-w-0 flex-1">
            <p className="line-clamp-2 text-sm font-medium">{item.title}</p>
            <p className="truncate text-xs text-muted-foreground">{[item.artist, duration].filter(Boolean).join(' · ')}</p>
          </div>
          <div className="flex shrink-0 flex-col gap-1 sm:flex-row">
            <Button size="sm" variant="outline" disabled={submit.isLoading || done} onClick={() => submit.mutate({ link: item.url })} aria-label={`${action}: ${item.title}`}>
              {!done && <PlusIcon />}{done ? t('onlineSearch.added') : submit.isLoading && submit.variables?.link === item.url ? t('common.loading') : action}
            </Button>
            <Button size="sm" variant="outline" disabled={submit.isLoading} title={t('onlineSearch.instrumentalHint')} aria-label={`${t('onlineSearch.instrumentalHint')}: ${item.title}`} onClick={() => submit.mutate({ link: item.url, instrumental: true })}>{t('onlineSearch.instrumental')}</Button>
          </div>
        </li>;
      })}
      </ul>
    </div>
  );
}

/** When no local library has been configured yet, online search is still available. */
export function EmptyLibraryOnlineSearch() {
  const [source, setSource] = useState<SearchPlatform>('youtube');
  const [term, setTerm] = useState('');
  const [query, setQuery] = useState('');
  const [importOnly, setImportOnly] = useState(false);
  const url = isVideoLink(term) ? term.trim() : undefined;
  return <div className="mx-auto flex w-full max-w-xl flex-col gap-2 p-4">
    <form className="flex min-w-0 gap-2" onSubmit={(event) => { event.preventDefault(); setQuery(term.trim()); }}>
      <SearchSourcePicker library={false} source={source} onChange={(value) => { if (value !== 'library') { setSource(value); setQuery(''); } }} />
      <Input className="min-w-0 flex-1" placeholder={t('remote.onlineQueue.searchOrLink')} aria-label={t('remote.onlineQueue.searchOrLink')} maxLength={2048} value={term} onChange={(event) => { setTerm(event.target.value); setQuery(''); }} />
      <Button type="submit" size="icon" disabled={!term.trim() || Boolean(url)} aria-label={t('onlineSearch.submit')}><SearchIcon /></Button>
    </form>
    <OnlineQueueModePicker importOnly={importOnly} onChange={setImportOnly} />
    <OnlineSearchResults key={importOnly ? 'import' : 'queue'} platform={source} query={query} url={url} queue={!importOnly} />
  </div>;
}
