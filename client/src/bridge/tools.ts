import { z } from 'zod';

import type { ToolError } from '@/types/ToolError';
import type { ToolErrorKind } from '@/types/ToolErrorKind';
import type { ToolKind } from '@/types/ToolKind';
import type { ToolProgressEvent } from '@/types/ToolProgressEvent';
import type { ToolSource } from '@/types/ToolSource';
import type { ToolState } from '@/types/ToolState';
import type { ToolStatusInfo } from '@/types/ToolStatusInfo';
import type { ToolsOverview } from '@/types/ToolsOverview';

import { invoke, isTauri, listen, type UnlistenFn } from './runtime';

const toolKindSchema: z.ZodType<ToolKind> = z.enum(['yt_dlp', 'ffmpeg', 'ffprobe', 'deno']);
const toolSourceSchema: z.ZodType<ToolSource> = z.enum(['configured', 'bundled', 'managed', 'path']);
const toolStateSchema: z.ZodType<ToolState> = z.enum([
  'checking',
  'downloading',
  'verifying',
  'installing',
  'ready',
  'failed',
  'cancelled',
  'missing',
]);
const toolErrorKindSchema: z.ZodType<ToolErrorKind> = z.enum([
  'offline',
  'dns_or_tls',
  'http_error',
  'checksum_mismatch',
  'unverified_manifest',
  'unsupported_platform',
  'disk_full_or_permission',
  'archive_corrupt',
  'smoke_test_failed',
  'cancelled',
  'unknown',
]);

const toolErrorSchema: z.ZodType<ToolError> = z.object({
  kind: toolErrorKindSchema,
  message: z.string(),
  fallbackNote: z.string(),
});

const toolProgressEventSchema: z.ZodType<ToolProgressEvent> = z.object({
  tool: toolKindSchema,
  state: toolStateSchema,
  bytesDownloaded: z.number(),
  totalBytes: z.number().nullable(),
  percent: z.number().nullable(),
  message: z.string(),
  error: toolErrorSchema.nullable(),
  blocking: z.boolean(),
});

const toolStatusInfoSchema: z.ZodType<ToolStatusInfo> = z.object({
  tool: toolKindSchema,
  displayName: z.string(),
  state: toolStateSchema,
  resolvedSource: toolSourceSchema.nullable(),
  resolvedPath: z.string().nullable(),
  configuredPath: z.string().nullable(),
  installedVersion: z.string().nullable(),
  pinnedVersion: z.string().nullable(),
  availableUpdate: z.string().nullable(),
  lastCheckedUnix: z.number().nullable(),
  sourceLabel: z.string().nullable(),
  releasePage: z.string().nullable(),
  error: toolErrorSchema.nullable(),
  offlineFallbackNote: z.string(),
});

const toolsOverviewSchema: z.ZodType<ToolsOverview> = z.object({
  tools: z.array(toolStatusInfoSchema),
  lastCheckedUnix: z.number().nullable(),
  anyActive: z.boolean(),
});

export const TOOL_PATH_OVERRIDES_SUPPORTED = isTauri;

export const getToolsStatus = async (): Promise<ToolsOverview> => {
  const value = await invoke('get_tools_status');
  return toolsOverviewSchema.parse(value);
};

export const ensureTool = async (tool: ToolKind, blocking = true): Promise<ToolStatusInfo> => {
  const value = await invoke('ensure_tool', { tool, blocking });
  return toolStatusInfoSchema.parse(value);
};

export const cancelToolDownload = async (tool: ToolKind): Promise<boolean> => {
  const value = await invoke<{ cancelled: boolean }>('cancel_tool_download', { tool });
  return value.cancelled;
};

export const checkToolUpdates = async (force = true): Promise<ToolsOverview> => {
  const value = await invoke('check_tool_updates', { force });
  return toolsOverviewSchema.parse(value);
};

export const updateTool = async (tool: ToolKind): Promise<ToolStatusInfo> => {
  const value = await invoke('update_tool', { tool });
  return toolStatusInfoSchema.parse(value);
};

export const redownloadTool = async (tool: ToolKind): Promise<ToolStatusInfo> => {
  const value = await invoke('redownload_tool', { tool });
  return toolStatusInfoSchema.parse(value);
};

export const setToolOverridePath = async (
  tool: ToolKind,
  path: string | null,
): Promise<ToolStatusInfo> => {
  const value = await invoke('set_tool_override_path', { tool, path });
  return toolStatusInfoSchema.parse(value);
};

export const listenToolProgress = async (
  cb: (event: ToolProgressEvent) => void,
): Promise<UnlistenFn> =>
  await listen<unknown>('tool-progress', ({ payload }) => {
    const parsed = toolProgressEventSchema.safeParse(payload);
    if (parsed.success) {
      cb(parsed.data);
    }
  });

export const listenToolsStatusChanged = async (
  cb: (overview: ToolsOverview) => void,
): Promise<UnlistenFn> =>
  await listen<unknown>('tools-status-changed', ({ payload }) => {
    const parsed = toolsOverviewSchema.safeParse(payload);
    if (parsed.success) {
      cb(parsed.data);
    }
  });
