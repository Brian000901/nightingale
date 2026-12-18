import { z } from 'zod';

import type { OnlineImportProgress } from '@/types/OnlineImportProgress';
import type { OnlineImportResult } from '@/types/OnlineImportResult';

import { invoke, listen, type UnlistenFn } from './runtime';
import { songSchema } from './schemas';

const onlineImportResultSchema: z.ZodType<OnlineImportResult> = z.object({
  song: songSchema,
  already_existed: z.boolean(),
  page_count: z.number().int().nullable().optional(),
  warnings: z.array(z.string()).default([]),
});

const onlineImportProgressSchema = z.object({
  stage: z.string(),
  message: z.string(),
  url: z.string(),
  percent: z.number().nullable(),
  estimated: z.boolean().default(false),
  downloaded_bytes: z.number().nonnegative().nullable().optional(),
  total_bytes: z.number().nonnegative().nullable().optional(),
  speed: z.string().optional(),
  eta: z.string().optional(),
  requestId: z.string().optional(),
});

export const importOnlineSong = async (
  url: string,
  autoAnalyze: boolean,
  onProgress?: (progress: OnlineImportProgress) => void,
): Promise<OnlineImportResult> => {
  // Correlate events to the invocation, including short links that the host
  // resolves to a different canonical URL. getRandomValues also works on LAN HTTP.
  const requestId = Array.from(crypto.getRandomValues(new Uint32Array(4))).join('-');
  let unlisten: UnlistenFn | undefined;
  try {
    if (onProgress) {
      unlisten = await listenOnlineImportProgress((event) => {
        if (event.requestId === requestId) onProgress(event);
      }).catch(() => undefined);
    }
    const value = await invoke('import_online_song', { url, auto_analyze: autoAnalyze, requestId });
    return onlineImportResultSchema.parse(value);
  } finally {
    unlisten?.();
  }
};

export const listenOnlineImportProgress = async (
  cb: (progress: OnlineImportProgress & { requestId?: string }) => void,
): Promise<UnlistenFn> =>
  await listen<unknown>('online-import-progress', ({ payload }) => {
    const parsed = onlineImportProgressSchema.safeParse(payload);
    if (parsed.success) {
      cb(parsed.data);
    }
  });
