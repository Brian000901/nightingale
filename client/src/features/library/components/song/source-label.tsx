import { GlobeIcon } from 'lucide-react';

import { SourceIcon } from '@/features/sources/components/source-icon';
import { sourceKindLabel } from '@/features/sources/lib/source-kind';
import { t } from '@/i18n';
import { useConfig } from '@/shared/config/use-config';
import { cn } from '@/shared/utils/cn';
import type { LibrarySource } from '@/types/LibrarySource';
import type { Song } from '@/types/Song';

const sourceKind = (
  song: Song,
  config: ReturnType<typeof useConfig>['data'],
): LibrarySource['kind'] => {
  const entry = config?.library_sources.find((candidate) => candidate.id === song.source_id);
  if (entry) {
    return entry.source.kind;
  }
  switch (song.origin.kind) {
    case 'jellyfin':
    case 'navidrome':
    case 'plex':
      return song.origin.kind;
    case 'local_file':
    case 'online_video':
    default:
      return 'folder';
  }
};

export const SourceLabel = ({ song, className }: { song: Song; className?: string }) => {
  const { data: config } = useConfig();

  if (song.origin.kind === 'online_video') {
    const label =
      song.origin.platform === 'youtube'
        ? t('onlineImport.platformYoutube')
        : t('onlineImport.platformBilibili');
    return (
      <span className={cn('flex min-w-0 items-center gap-1.5', className)}>
        <GlobeIcon className="size-3.5 shrink-0" aria-hidden="true" />
        <span className="min-w-0 truncate">{label}</span>
      </span>
    );
  }

  if ((config?.library_sources.length ?? 0) <= 1) {
    return null;
  }

  const kind = sourceKind(song, config);

  return (
    <span className={cn('flex min-w-0 items-center gap-1.5', className)}>
      <SourceIcon kind={kind} className="size-3.5 shrink-0" />
      <span className="min-w-0 truncate">{sourceKindLabel(kind)}</span>
    </span>
  );
};
