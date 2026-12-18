import { EmptyLibraryOnlineSearch } from '@/features/sources/components/online-search';
import { EmptyLibrary } from './components/empty-library';
import { Library } from './components/library';
import { useSongsMeta } from './queries/use-songs';

export const LibraryPage = () => {
  const { data: meta, isLoading } = useSongsMeta();

  if (isLoading) {
    return null;
  }

  return typeof meta?.folder === 'string' && meta.folder !== '' ? <Library /> : <div className="min-h-0 flex-1 overflow-y-auto"><EmptyLibraryOnlineSearch /><EmptyLibrary /></div>;
};

