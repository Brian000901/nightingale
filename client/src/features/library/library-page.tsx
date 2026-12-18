import { EmptyLibraryOnlineSearch } from '@/features/sources/components/online-search';
import { OnlineRequests } from '@/features/sources/components/online-requests';
import { EmptyLibrary } from './components/empty-library';
import { Library } from './components/library';
import { useSongsMeta } from './queries/use-songs';

export const LibraryPage = () => {
  const { data: meta, isLoading } = useSongsMeta();

  if (isLoading) {
    return null;
  }

  // Online imports live in the database even with no configured local folder.
  const hasLibrary = Boolean(meta?.folder) || (meta?.songs_count ?? 0) + (meta?.videos_count ?? 0) > 0;
  return hasLibrary ? <Library /> : (
    <div className="min-h-0 flex-1 overflow-y-auto">
      <EmptyLibraryOnlineSearch />
      <div className="mx-auto w-full max-w-xl px-4"><OnlineRequests /></div>
      <EmptyLibrary />
    </div>
  );
};

