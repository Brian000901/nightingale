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

const onlineImportProgressSchema: z.ZodType<OnlineImportProgress> = z.object({
  stage: z.string(),
  message: z.string(),
  url: z.string(),
  percent: z.number().nullable(),
  downloaded_bytes: z.number().nullable().optional(),
  total_bytes: z.number().nullable().optional(),
  speed: z.string().optional(),
  eta: z.string().optional(),
});

export const importOnlineSong = async (
  url: string,
  autoAnalyze: boolean,
): Promise<OnlineImportResult> => {
  const value = await invoke('import_online_song', { url, auto_analyze: autoAnalyze });
  return onlineImportResultSchema.parse(value);
};

export const listenOnlineImportProgress = async (
  cb: (progress: OnlineImportProgress) => void,
): Promise<UnlistenFn> =>
  await listen<unknown>('online-import-progress', ({ payload }) => {
    const parsed = onlineImportProgressSchema.safeParse(payload);
    if (parsed.success) {
      cb(parsed.data);
    }
  });
