import { z } from 'zod';

import type { OnlineImportProgress } from '@/types/OnlineImportProgress';
import type { OnlineImportResult } from '@/types/OnlineImportResult';
import type { Song } from '@/types/Song';

import { invoke, isTauri, listen, type UnlistenFn } from './runtime';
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
});

const backgroundUploadSessionSchema = z.object({
  session_id: z.string(),
  upload_url: z.string(),
  qr_svg: z.string().nullable(),
  expires_at_unix: z.number(),
  song_file_hash: z.string().nullable(),
});

export type BackgroundUploadSession = z.infer<typeof backgroundUploadSessionSchema>;

const revokeSessionSchema = z.object({
  revoked: z.boolean(),
});

const songBackgroundUpdatedSchema = z.object({
  file_hash: z.string().nullable(),
  background_id: z.string().nullable(),
});

export type SongBackgroundUpdatedEvent = z.infer<typeof songBackgroundUpdatedSchema>;

export const importOnlineSong = async (
  url: string,
  autoAnalyze: boolean,
): Promise<OnlineImportResult> => {
  const value = await invoke('import_online_song', { url, auto_analyze: autoAnalyze });
  return onlineImportResultSchema.parse(value);
};

export const setSongCustomBackground = async (
  fileHash: string,
  backgroundId: string | null,
): Promise<Song> => {
  const value = await invoke('set_song_custom_background', {
    file_hash: fileHash,
    background_id: backgroundId,
  });
  return songSchema.parse(value);
};

export const createBackgroundUploadSession = async (params: {
  fileHash?: string | null;
  songTitle?: string | null;
}): Promise<BackgroundUploadSession> => {
  const payload = {
    file_hash: params.fileHash ?? null,
    song_title: params.songTitle ?? null,
  };

  if (isTauri) {
    const value = await invoke('create_background_upload_session', payload);
    return backgroundUploadSessionSchema.parse(value);
  }

  const response = await fetch('/api/remote-bg/sessions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const body = await response.text().catch(() => '');
    throw new Error(body || `HTTP ${response.status}`);
  }
  const value: unknown = await response.json();
  return backgroundUploadSessionSchema.parse(value);
};

export const revokeBackgroundUploadSession = async (
  sessionId: string,
): Promise<{ revoked: boolean }> => {
  const value = await invoke('revoke_background_upload_session', { session_id: sessionId });
  return revokeSessionSchema.parse(value);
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

export const listenSongBackgroundUpdated = async (
  cb: (event: SongBackgroundUpdatedEvent) => void,
): Promise<UnlistenFn> =>
  await listen<unknown>('song-background-updated', ({ payload }) => {
    const parsed = songBackgroundUpdatedSchema.safeParse(payload);
    if (parsed.success) {
      cb(parsed.data);
    }
  });
