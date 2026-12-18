import { useQueryClient } from '@tanstack/react-query';
import { TrophyIcon } from 'lucide-react';
import { Fragment } from 'react';
import { toast } from 'sonner';

import { setSongCustomBackground } from '@/bridge/online-import';
import { exportSongNge } from '@/bridge/playback';
import { useAnalysis } from '@/features/library/hooks/use-analysis';
import { useDialog } from '@/features/menu/hooks/use-dialog';
import { useProfiles } from '@/features/profiles/queries/use-profiles';
import { t } from '@/i18n';
import { Badge } from '@/shared/components/ui/badge';
import { Separator } from '@/shared/components/ui/separator';
import { useConfig } from '@/shared/config/use-config';
import { CONFIG, SONGS } from '@/shared/query-keys';
import type { Song } from '@/types/Song';

import type { SongStatusInfo } from '../song/song-status';
import { ActionItem } from './action-item';
import { buildActionGroups } from './song-actions';

type ActionsSectionProps = {
  song: Song;
  status: SongStatusInfo;
  analysisBusy: boolean;
  supportsAnalysisActions: boolean;
  onOpenRemoteBg: () => void;
};

const run =
  (
    message: string,
    action: () => void | boolean | undefined | Promise<void | boolean | undefined>,
    onFalse?: string,
  ) =>
  async (): Promise<void> => {
    const result = await action();
    toast.info(
      result === false && typeof onFalse === 'string' && onFalse !== '' ? onFalse : message,
    );
  };

function activeBackgroundStatusLabel(
  song: Song,
  customBackgrounds: readonly { id: string; name: string }[],
): string {
  const customId = song.custom_background_id;
  if (typeof customId === 'string' && customId !== '') {
    const match = customBackgrounds.find((bg) => bg.id === customId);
    return match !== undefined
      ? t('library.songDetails.backgroundStatusCustomNamed', { name: match.name })
      : t('library.songDetails.backgroundStatusCustom');
  }
  if (song.is_video) {
    return t('library.songDetails.backgroundStatusOriginalVideo');
  }
  return t('library.songDetails.backgroundStatusDefault');
}

export const ActionsSection = ({
  song,
  status,
  analysisBusy,
  supportsAnalysisActions,
  onOpenRemoteBg,
}: ActionsSectionProps) => {
  const queryClient = useQueryClient();
  const { setMode } = useDialog();
  const analysis = useAnalysis();
  const { data: profiles } = useProfiles();
  const { data: config } = useConfig();
  const hasScores = profiles?.scores.some((score) => score.song_hash === song.file_hash) ?? false;

  const onExport = async (): Promise<void> => {
    try {
      const result = await exportSongNge(song.file_hash);
      if (result?.delivery === 'filesystem') {
        toast.success(t('library.songActions.exported', { title: song.title }), {
          description: result.path,
        });
      } else if (result !== undefined) {
        toast.success(t('library.songActions.exported', { title: song.title }));
      }
    } catch (error) {
      toast.error(
        t('library.songActions.exportFailed', {
          error: error instanceof Error ? error.message : String(error),
        }),
      );
    }
  };

  const onRevertBackground = async (): Promise<void> => {
    try {
      await setSongCustomBackground(song.file_hash, null);
      void queryClient.invalidateQueries({ queryKey: SONGS });
      void queryClient.invalidateQueries({ queryKey: CONFIG });
      toast.success(t('library.songActions.revertedOriginalVideo', { title: song.title }));
    } catch (error) {
      toast.error(
        t('playback.background.updateFailed', {
          error: error instanceof Error ? error.message : String(error),
        }),
      );
    }
  };

  const groups = buildActionGroups({
    song,
    status,
    analysisBusy,
    supportsAnalysisActions,
    analysis,
    onEditLyrics: () => setMode({ mode: 'edit-lyrics', song }),
    onChangeLanguage: () => setMode({ mode: 'language', song }),
    onExport: () => {
      void onExport();
    },
    onViewLyrics: () => setMode({ mode: 'view-lyrics', song }),
    onOpenRemoteBg,
    onRevertBackground: () => {
      void onRevertBackground();
    },
    run,
  });

  if (hasScores) {
    groups.unshift([
      {
        icon: TrophyIcon,
        title: 'library.songDetails.actionsSection.leaderboard',
        description: 'library.songDetails.actionsSection.viewTheBestScoreFromEachProfile',
        onClick: () => setMode({ mode: 'song-leaderboard', song }),
      },
    ]);
  }

  const backgroundLabel = activeBackgroundStatusLabel(song, config?.custom_backgrounds ?? []);

  return (
    <section className="px-2 py-4" aria-labelledby="song-actions-heading">
      <div className="mb-2 flex items-center justify-between gap-2 px-2">
        <h3 id="song-actions-heading" className="text-xs font-semibold">
          {t('common.actions.label')}
        </h3>
        <Badge variant="outline" className="max-w-44 truncate text-[0.625rem]">
          {backgroundLabel}
        </Badge>
      </div>
      <div className="flex flex-col gap-1">
        {groups.map((group, groupIndex) => (
          <Fragment key={group.map((item) => item.title).join('|')}>
            {groupIndex > 0 ? <Separator className="my-1" /> : null}
            {group.map((item) => (
              <ActionItem key={item.title} {...item} />
            ))}
          </Fragment>
        ))}
      </div>
    </section>
  );
};
