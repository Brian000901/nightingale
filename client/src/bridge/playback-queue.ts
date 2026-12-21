import { z } from 'zod';

import { invoke, listen, type UnlistenFn } from './runtime';
import { songSchema } from './schemas';

const playbackQueueEntrySchema = z.object({
  id: z.string(),
  song: songSchema,
  tempo: z.number(),
  keyOffset: z.number(),
  requestedBy: z.string().nullable().optional(),
  instrumental: z.boolean().optional(),
  analysisStatus: z.union([z.literal('Queued'), z.object({ Analyzing: z.number() }), z.object({ Failed: z.string() })]).nullable().optional(),
  analysisLive: z.object({ provider: z.string().nullable(), phase: z.string().nullable() }).nullable().optional(),
});
const playbackQueueSchema = z.array(playbackQueueEntrySchema);

export type PlaybackQueueEntry = z.infer<typeof playbackQueueEntrySchema>;

const parseQueue = (value: unknown): PlaybackQueueEntry[] => playbackQueueSchema.parse(value);

export const loadPlaybackQueue = async (): Promise<PlaybackQueueEntry[]> =>
  parseQueue(await invoke('load_playback_queue'));

type AddPlaybackQueueEntryArgs = {
  fileHash: string;
  sourceId: string | null;
  tempo: number;
  keyOffset: number;
  addToFront?: boolean;
  instrumental?: boolean;
};

export const addPlaybackQueueEntry = async ({
  fileHash,
  sourceId,
  tempo,
  keyOffset,
  addToFront = false,
  instrumental = false,
}: AddPlaybackQueueEntryArgs): Promise<PlaybackQueueEntry[]> =>
  parseQueue(
    await invoke('add_playback_queue_entry', {
      fileHash,
      sourceId,
      tempo,
      keyOffset,
      addToFront,
      instrumental,
    }),
  );

export const movePlaybackQueueEntry = async (
  id: string,
  targetIndex: number,
): Promise<PlaybackQueueEntry[]> =>
  parseQueue(await invoke('move_playback_queue_entry', { id, targetIndex }));

export const removePlaybackQueueEntry = async (id: string): Promise<PlaybackQueueEntry[]> =>
  parseQueue(await invoke('remove_playback_queue_entry', { id }));

export const clearPlaybackQueue = async (): Promise<PlaybackQueueEntry[]> =>
  parseQueue(await invoke('clear_playback_queue'));

export const onPlaybackQueueChanged = async (
  callback: (entries: PlaybackQueueEntry[]) => void,
): Promise<UnlistenFn> =>
  await listen<unknown>('playback-queue-changed', ({ payload }) => callback(parseQueue(payload)));

