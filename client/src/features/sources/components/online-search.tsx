import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { LinkIcon, PlusIcon, SearchIcon } from 'lucide-react';
import { useState } from 'react';
import { toast } from 'sonner';

import { importOnlineSong } from '@/bridge/online-import';
import { parseOnlineImportError } from '@/bridge/online-auth';
import { invoke } from '@/bridge/runtime';
import { useQueueRequestCooldown, type QueueRequestCooldown } from '@/features/playback-queue/use-queue-request-cooldown';
import { t } from '@/i18n';
import { Button } from '@/shared/components/ui/button';
import { Input } from '@/shared/components/ui/input';
import { MENU, SONGS, SONGS_META, ANALYSIS_QUEUE, ONLINE_REQUESTS } from '@/shared/query-keys';
import type { OnlineImportProgress } from '@/types/OnlineImportProgress';
import { OnlineDownloadProgress } from './online-download-progress';

export type SearchSource = 'library' | 'youtube' | 'bilibili';
export type SearchPlatform = Exclude<SearchSource, 'library'>;
type Result = { url: string; title: string; artist: string; duration_secs: number | null };
type OnlineRequestMode = 'queue' | 'import' | 'instrumental';
export { ONLINE_REQUESTS } from '@/shared/query-keys';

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

export function QueueCooldownNotice({ seconds }: { seconds: number }) {
  return seconds > 0 ? <p role="status" className="text-xs text-muted-foreground">{t('remote.queue.cooldown', { seconds })}</p> : null;
}

export function OnlineSearchResults({ platform, query, url, queue, allowImport = false, requestCooldown }: {
  platform: SearchPlatform;
  query: string;
  url?: string;
  queue: boolean;
  allowImport?: boolean;
  requestCooldown: QueueRequestCooldown;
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
    mutationFn: async ({ link, mode }: { link: string; mode: OnlineRequestMode }) => {
      if (mode !== 'import') await invoke('submit_online_queue_request', { url: link, instrumental: mode === 'instrumental' });
      else {
        setImportProgress(null);
        await importOnlineSong(link, true, setImportProgress);
      }
      return { link, mode };
    },
    onSuccess: ({ link, mode }) => {
      if (mode !== 'import') {
        requestCooldown.finish(true);
        void client.invalidateQueries({ queryKey: ONLINE_REQUESTS });
        toast.success(t('remote.onlineQueue.accepted'));
      } else {
        setAccepted((previous) => [...previous, link]);
        for (const queryKey of [SONGS, SONGS_META, MENU, ANALYSIS_QUEUE]) {
          void client.invalidateQueries({ queryKey });
        }
        toast.success(t('onlineSearch.imported'));
      }
    },
    onError: (error: Error, { mode }) => {
      if (mode !== 'import') requestCooldown.finish(false);
      toast.error(error.message);
    },
    onSettled: () => setImportProgress(null),
  });
  const submitRequest = (link: string, mode: OnlineRequestMode = queue ? 'queue' : 'import') => {
    if (submit.isLoading || (mode !== 'import' && !requestCooldown.begin())) return;
    submit.mutate({ link, mode });
  };
  const isImporting = submit.isLoading && submit.variables?.mode === 'import';
  const action = t(queue ? 'onlineSearch.queue' : 'onlineSearch.import');
  if (url) {
    const link = normalizeVideoLink(url);
    return <div className="flex flex-col gap-2">
      <div className="flex flex-wrap gap-2">
        <Button className="min-w-0 flex-1" disabled={submit.isLoading || requestCooldown.blocked} onClick={() => submitRequest(link, 'queue')}>
          <LinkIcon />{submit.isLoading && submit.variables?.mode === 'queue' ? t('common.loading') : t('onlineSearch.queue')}
        </Button>
        {allowImport && <Button variant="outline" disabled={submit.isLoading || accepted.includes(link)} onClick={() => submitRequest(link, 'import')}>
          {accepted.includes(link) ? t('onlineSearch.added') : isImporting ? t('common.loading') : t('onlineSearch.import')}
        </Button>}
        <Button variant="outline" disabled={submit.isLoading || requestCooldown.blocked} title={t('onlineSearch.instrumentalHint')} onClick={() => submitRequest(link, 'instrumental')}>{t('onlineSearch.instrumental')}</Button>
      </div>
      {isImporting && <OnlineDownloadProgress progress={importProgress} />}
    </div>;
  }
  if (!query) return <p className="text-sm text-muted-foreground">{t('onlineSearch.enterQuery')}</p>;
  if (results.isFetching && !results.data) return <p role="status" className="py-2 text-sm">{t('onlineSearch.searching')}</p>;
  if (results.isError) {
    const error = parseOnlineImportError(results.error instanceof Error ? results.error.message : String(results.error ?? ''), platform);
    return <div role="alert" className="grid gap-2">
      <p className="text-sm text-destructive">{error.code === 'unknown' ? t('onlineSearch.failed') : t(error.titleKey)}</p>
      <p className="text-xs text-muted-foreground">{error.code === 'unknown' ? error.detail : t(error.actionableHintKey)}</p>
      <Button variant="outline" onClick={() => void results.refetch()}>{t('remote.background.retry')}</Button>
    </div>;
  }
  const items = results.data ?? [];
  if (!items.length) return <p className="text-sm text-muted-foreground">{t('remote.queue.noResults')}</p>;
  return (
    <ul className="min-h-0 space-y-1 overflow-y-auto">
      {items.map((item) => {
        const duration = item.duration_secs === null ? '' : `${Math.floor(item.duration_secs / 60)}:${String(Math.floor(item.duration_secs % 60)).padStart(2, '0')}`;
        const done = !queue && accepted.includes(item.url);
        return <li key={item.url} className="flex min-w-0 items-center gap-2 rounded-md border p-2">
          <div className="min-w-0 flex-1">
            <p className="line-clamp-2 text-sm font-medium">{item.title}</p>
            <p className="truncate text-xs text-muted-foreground">{[item.artist, duration].filter(Boolean).join(' · ')}</p>
            {isImporting && submit.variables?.link === item.url && <OnlineDownloadProgress progress={importProgress} />}
          </div>
          <div className="flex shrink-0 flex-col gap-1 sm:flex-row">
            <Button size="sm" variant="outline" disabled={submit.isLoading || done || (queue && requestCooldown.blocked)} onClick={() => submitRequest(item.url)} aria-label={`${action}: ${item.title}`}>
              {!done && <PlusIcon />}{done ? t('onlineSearch.added') : submit.isLoading && submit.variables?.link === item.url ? t('common.loading') : action}
            </Button>
            <Button size="sm" variant="outline" disabled={submit.isLoading || requestCooldown.blocked} title={t('onlineSearch.instrumentalHint')} aria-label={`${t('onlineSearch.instrumentalHint')}: ${item.title}`} onClick={() => submitRequest(item.url, 'instrumental')}>{t('onlineSearch.instrumental')}</Button>
          </div>
        </li>;
      })}
    </ul>
  );
}

/** When no local library has been configured yet, online search is still available. */
export function EmptyLibraryOnlineSearch() {
  const [source, setSource] = useState<SearchPlatform>('youtube');
  const [term, setTerm] = useState('');
  const [query, setQuery] = useState('');
  const [importOnly, setImportOnly] = useState(false);
  const requestCooldown = useQueueRequestCooldown(() => { setTerm(''); setQuery(''); });
  const url = isVideoLink(term) ? term.trim() : undefined;
  return <div className="mx-auto flex w-full max-w-xl flex-col gap-2 p-4">
    <form className="flex min-w-0 gap-2" onSubmit={(event) => { event.preventDefault(); setQuery(term.trim()); }}>
      <SearchSourcePicker library={false} source={source} onChange={(value) => { if (value !== 'library') { setSource(value); setQuery(''); } }} />
      <Input className="min-w-0 flex-1" placeholder={t('remote.onlineQueue.searchOrLink')} aria-label={t('remote.onlineQueue.searchOrLink')} maxLength={2048} value={term} disabled={requestCooldown.submitting} onChange={(event) => { setTerm(event.target.value); setQuery(''); }} />
      <Button type="submit" size="icon" disabled={!term.trim() || Boolean(url)} aria-label={t('onlineSearch.submit')}><SearchIcon /></Button>
    </form>
    <QueueCooldownNotice seconds={requestCooldown.seconds} />
    {!url && <OnlineQueueModePicker importOnly={importOnly} onChange={setImportOnly} />}
    <OnlineSearchResults key={importOnly ? 'import' : 'queue'} platform={source} query={query} url={url} queue={!importOnly} allowImport requestCooldown={requestCooldown} />
  </div>;
}
