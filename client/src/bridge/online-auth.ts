import { z } from 'zod';

import type { TranslationKey } from '@/i18n';
import type { BilibiliQrPollResult } from '@/types/BilibiliQrPollResult';
import type { BilibiliQrPollStatus } from '@/types/BilibiliQrPollStatus';
import type { BilibiliQrStart } from '@/types/BilibiliQrStart';
import type { DetectedBrowser } from '@/types/DetectedBrowser';
import type { DetectedBrowserProfile } from '@/types/DetectedBrowserProfile';
import type { DetectedJsRuntime } from '@/types/DetectedJsRuntime';
import type { JsRuntimeKind } from '@/types/JsRuntimeKind';
import type { JsRuntimeStatus } from '@/types/JsRuntimeStatus';
import type { OnlineAuthCapabilities } from '@/types/OnlineAuthCapabilities';
import type { OnlineAuthMethod } from '@/types/OnlineAuthMethod';
import type { OnlineAuthOverview } from '@/types/OnlineAuthOverview';
import type { OnlineAuthStatus } from '@/types/OnlineAuthStatus';
import type { OnlineAuthTestResult } from '@/types/OnlineAuthTestResult';
import type { OnlineVideoPlatform } from '@/types/OnlineVideoPlatform';
import type { PlatformAuthRecord } from '@/types/PlatformAuthRecord';

import { invoke, isTauri } from './runtime';

export const MAX_COOKIES_FILE_BYTES = 2 * 1024 * 1024;

const onlineVideoPlatformSchema: z.ZodType<OnlineVideoPlatform> = z.enum(['youtube', 'bilibili']);

const onlineAuthMethodSchema: z.ZodType<OnlineAuthMethod> = z.enum([
  'none',
  'browser_cookies',
  'cookies_file',
  'bilibili_qr',
]);

const onlineAuthStatusSchema: z.ZodType<OnlineAuthStatus> = z.enum([
  'not_configured',
  'signed_in',
  'expired',
  'error',
]);

const platformAuthRecordSchema: z.ZodType<PlatformAuthRecord> = z.object({
  platform: onlineVideoPlatformSchema,
  method: onlineAuthMethodSchema,
  browser: z.string().nullable(),
  profile: z.string().nullable(),
  status: onlineAuthStatusSchema,
  account_label: z.string().nullable(),
  verified_at_unix: z.number().nullable(),
  updated_at_unix: z.number().nullable(),
  last_error_code: z.string().nullable(),
  last_error_message: z.string().nullable(),
  cookie_count: z.number().int().nullable(),
  cookie_earliest_expiry_unix: z.number().nullable(),
});

const jsRuntimeKindSchema: z.ZodType<JsRuntimeKind> = z.enum(['deno', 'node']);

const detectedJsRuntimeSchema: z.ZodType<DetectedJsRuntime> = z.object({
  kind: jsRuntimeKindSchema,
  path: z.string(),
  source: z.string(),
  version: z.string().nullable(),
  meets_recommended_version: z.boolean(),
});

const jsRuntimeStatusSchema: z.ZodType<JsRuntimeStatus> = z.object({
  available: z.boolean(),
  selected: detectedJsRuntimeSchema.nullable(),
  warning: z.string().nullable(),
});

const onlineAuthCapabilitiesSchema: z.ZodType<OnlineAuthCapabilities> = z.object({
  browser_cookies_supported: z.boolean(),
  youtube_oauth_supported: z.boolean(),
  youtube_oauth_note: z.string(),
  bilibili_qr_supported: z.boolean(),
  js_runtime: jsRuntimeStatusSchema,
});

const onlineAuthOverviewSchema: z.ZodType<OnlineAuthOverview> = z.object({
  youtube: platformAuthRecordSchema,
  bilibili: platformAuthRecordSchema,
  capabilities: onlineAuthCapabilitiesSchema,
});

const detectedBrowserProfileSchema: z.ZodType<DetectedBrowserProfile> = z.object({
  id: z.string(),
  display_name: z.string(),
});

const detectedBrowserSchema: z.ZodType<DetectedBrowser> = z.object({
  id: z.string(),
  display_name: z.string(),
  profiles: z.array(detectedBrowserProfileSchema),
  note: z.string().nullable(),
});

const onlineAuthTestResultSchema: z.ZodType<OnlineAuthTestResult> = z.object({
  record: platformAuthRecordSchema,
  ok: z.boolean(),
  error_code: z.string().nullable(),
  error_message: z.string().nullable(),
  warnings: z.array(z.string()).default([]),
});

const bilibiliQrStartSchema: z.ZodType<BilibiliQrStart> = z.object({
  session_id: z.string(),
  qr_svg: z.string().nullable(),
  qr_url: z.string(),
  expires_at_unix: z.number(),
});

const bilibiliQrPollStatusSchema: z.ZodType<BilibiliQrPollStatus> = z.enum([
  'waiting_scan',
  'scanned_waiting_confirm',
  'confirmed',
  'expired',
  'cancelled',
  'error',
]);

const bilibiliQrPollResultSchema: z.ZodType<BilibiliQrPollResult> = z.object({
  session_id: z.string(),
  status: bilibiliQrPollStatusSchema,
  message: z.string(),
  record: platformAuthRecordSchema.nullable(),
});

const bilibiliQrCancelSchema = z.object({
  cancelled: z.boolean(),
});

export const getOnlineAuthOverview = async (): Promise<OnlineAuthOverview> => {
  const value = await invoke('online_auth_get_overview');
  return onlineAuthOverviewSchema.parse(value);
};

export const detectOnlineAuthBrowsers = async (): Promise<DetectedBrowser[]> => {
  const value = await invoke('online_auth_detect_browsers');
  return z.array(detectedBrowserSchema).parse(value);
};

export const setPlatformBrowserAuth = async (
  platform: OnlineVideoPlatform,
  browser: string,
  profile?: string | null,
): Promise<PlatformAuthRecord> => {
  const value = await invoke('online_auth_set_browser', {
    platform,
    browser,
    profile: profile ?? null,
  });
  return platformAuthRecordSchema.parse(value);
};

export const importPlatformCookiesText = async (
  platform: OnlineVideoPlatform,
  content: string,
): Promise<PlatformAuthRecord> => {
  const value = await invoke('online_auth_import_cookies_text', {
    platform,
    content,
  });
  return platformAuthRecordSchema.parse(value);
};

export const uploadCookiesFile = async (
  platform: OnlineVideoPlatform,
  file: File,
): Promise<PlatformAuthRecord> => {
  if (file.size > MAX_COOKIES_FILE_BYTES) {
    throw new Error('[file_size_exceeded] Cookies file exceeds the 2 MiB limit.');
  }

  if (isTauri) {
    const content = await file.text();
    return importPlatformCookiesText(platform, content);
  }

  if (!window.isSecureContext) {
    throw new Error('Account credentials can only be uploaded over HTTPS or localhost.');
  }
  const form = new FormData();
  form.append('platform', platform);
  form.append('file', file);

  const response = await fetch('/api/online-auth/cookies/upload', {
    method: 'POST',
    body: form,
  });

  if (!response.ok) {
    const body = await response.text().catch(() => '');
    throw new Error(body !== '' ? body : `HTTP ${response.status}`);
  }

  const value: unknown = await response.json();
  return platformAuthRecordSchema.parse(value);
};

export const testPlatformAuth = async (
  platform: OnlineVideoPlatform,
): Promise<OnlineAuthTestResult> => {
  const value = await invoke('online_auth_test', { platform });
  return onlineAuthTestResultSchema.parse(value);
};

export const clearPlatformAuth = async (
  platform: OnlineVideoPlatform,
): Promise<PlatformAuthRecord> => {
  const value = await invoke('online_auth_clear', { platform });
  return platformAuthRecordSchema.parse(value);
};

export const startBilibiliQrLogin = async (): Promise<BilibiliQrStart> => {
  const value = await invoke('online_auth_bilibili_qr_start', {});
  return bilibiliQrStartSchema.parse(value);
};

export const pollBilibiliQrLogin = async (sessionId: string): Promise<BilibiliQrPollResult> => {
  const value = await invoke('online_auth_bilibili_qr_poll', {
    session_id: sessionId,
  });
  return bilibiliQrPollResultSchema.parse(value);
};

export const cancelBilibiliQrLogin = async (sessionId: string): Promise<{ cancelled: boolean }> => {
  const value = await invoke('online_auth_bilibili_qr_cancel', {
    session_id: sessionId,
  });
  return bilibiliQrCancelSchema.parse(value);
};

export type OnlineImportErrorCode =
  | 'login_required'
  | 'age_restricted'
  | 'membership_required'
  | 'geo_restricted'
  | 'auth_expired'
  | 'browser_locked'
  | 'browser_decryption_failed'
  | 'browser_profile_not_found'
  | 'browser_permission_denied'
  | 'cookie_invalid'
  | 'private_or_deleted'
  | 'live_stream_unsupported'
  | 'duration_exceeded'
  | 'file_size_exceeded'
  | 'format_unavailable'
  | 'network_or_timeout'
  | 'bilibili_http_567'
  | 'bilibili_http_403'
  | 'bilibili_search_blocked'
  | 'tool_missing'
  | 'already_importing'
  | 'invalid_url'
  | 'unsupported_host'
  | 'ssrf_blocked'
  | 'download_failed'
  | 'io'
  | 'unknown';

export type OnlineImportErrorCategory = 'auth' | 'browser' | 'restriction' | 'input' | 'system';

export type ParsedOnlineImportError = {
  code: OnlineImportErrorCode;
  detail: string;
  category: OnlineImportErrorCategory;
  requiresAuth: boolean;
  isExpired: boolean;
  platformHint: OnlineVideoPlatform | null;
  titleKey: TranslationKey;
  actionableHintKey: TranslationKey;
};

type ErrorMetadata = {
  category: OnlineImportErrorCategory;
  requiresAuth: boolean;
  isExpired: boolean;
  titleKey: TranslationKey;
  actionableHintKey: TranslationKey;
};

const ERROR_METADATA = new Map<OnlineImportErrorCode, ErrorMetadata>([
  [
    'login_required',
    {
      category: 'auth',
      requiresAuth: true,
      isExpired: false,
      titleKey: 'onlineImport.errors.loginRequiredTitle',
      actionableHintKey: 'onlineImport.errors.loginRequiredHint',
    },
  ],
  [
    'age_restricted',
    {
      category: 'restriction',
      requiresAuth: false,
      isExpired: false,
      titleKey: 'onlineImport.errors.ageRestrictedTitle',
      actionableHintKey: 'onlineImport.errors.ageRestrictedHint',
    },
  ],
  [
    'membership_required',
    {
      category: 'restriction',
      requiresAuth: false,
      isExpired: false,
      titleKey: 'onlineImport.errors.membershipRequiredTitle',
      actionableHintKey: 'onlineImport.errors.membershipRequiredHint',
    },
  ],
  [
    'auth_expired',
    {
      category: 'auth',
      requiresAuth: true,
      isExpired: true,
      titleKey: 'onlineImport.errors.authExpiredTitle',
      actionableHintKey: 'onlineImport.errors.authExpiredHint',
    },
  ],
  [
    'browser_locked',
    {
      category: 'browser',
      requiresAuth: true,
      isExpired: false,
      titleKey: 'onlineImport.errors.browserLockedTitle',
      actionableHintKey: 'onlineImport.errors.browserLockedHint',
    },
  ],
  [
    'browser_decryption_failed',
    {
      category: 'browser',
      requiresAuth: true,
      isExpired: false,
      titleKey: 'onlineImport.errors.browserDecryptionFailedTitle',
      actionableHintKey: 'onlineImport.errors.browserDecryptionFailedHint',
    },
  ],
  [
    'browser_profile_not_found',
    {
      category: 'browser',
      requiresAuth: true,
      isExpired: false,
      titleKey: 'onlineImport.errors.browserProfileNotFoundTitle',
      actionableHintKey: 'onlineImport.errors.browserProfileNotFoundHint',
    },
  ],
  [
    'browser_permission_denied',
    {
      category: 'browser',
      requiresAuth: true,
      isExpired: false,
      titleKey: 'onlineImport.errors.browserPermissionDeniedTitle',
      actionableHintKey: 'onlineImport.errors.browserPermissionDeniedHint',
    },
  ],
  [
    'cookie_invalid',
    {
      category: 'auth',
      requiresAuth: true,
      isExpired: false,
      titleKey: 'onlineImport.errors.cookieInvalidTitle',
      actionableHintKey: 'onlineImport.errors.cookieInvalidHint',
    },
  ],
  [
    'geo_restricted',
    {
      category: 'restriction',
      requiresAuth: false,
      isExpired: false,
      titleKey: 'onlineImport.errors.geoRestrictedTitle',
      actionableHintKey: 'onlineImport.errors.geoRestrictedHint',
    },
  ],
  [
    'private_or_deleted',
    {
      category: 'restriction',
      requiresAuth: false,
      isExpired: false,
      titleKey: 'onlineImport.errors.privateOrDeletedTitle',
      actionableHintKey: 'onlineImport.errors.privateOrDeletedHint',
    },
  ],
  [
    'live_stream_unsupported',
    {
      category: 'restriction',
      requiresAuth: false,
      isExpired: false,
      titleKey: 'onlineImport.errors.liveStreamUnsupportedTitle',
      actionableHintKey: 'onlineImport.errors.liveStreamUnsupportedHint',
    },
  ],
  [
    'duration_exceeded',
    {
      category: 'restriction',
      requiresAuth: false,
      isExpired: false,
      titleKey: 'onlineImport.errors.durationExceededTitle',
      actionableHintKey: 'onlineImport.errors.durationExceededHint',
    },
  ],
  [
    'file_size_exceeded',
    {
      category: 'restriction',
      requiresAuth: false,
      isExpired: false,
      titleKey: 'onlineImport.errors.fileSizeExceededTitle',
      actionableHintKey: 'onlineImport.errors.fileSizeExceededHint',
    },
  ],
  [
    'format_unavailable',
    {
      category: 'system',
      requiresAuth: false,
      isExpired: false,
      titleKey: 'onlineImport.errors.formatUnavailableTitle',
      actionableHintKey: 'onlineImport.errors.formatUnavailableHint',
    },
  ],
  [
    'bilibili_http_567',
    {
      category: 'system',
      requiresAuth: false,
      isExpired: false,
      titleKey: 'onlineImport.errors.bilibiliHttp567Title',
      actionableHintKey: 'onlineImport.errors.bilibiliHttp567Hint',
    },
  ],
  [
    'bilibili_http_403',
    {
      category: 'system',
      requiresAuth: false,
      isExpired: false,
      titleKey: 'onlineImport.errors.bilibiliHttp403Title',
      actionableHintKey: 'onlineImport.errors.bilibiliHttp403Hint',
    },
  ],
  [
    'bilibili_search_blocked',
    {
      category: 'system',
      requiresAuth: false,
      isExpired: false,
      titleKey: 'onlineImport.errors.bilibiliSearchBlockedTitle',
      actionableHintKey: 'onlineImport.errors.bilibiliSearchBlockedHint',
    },
  ],
  [
    'network_or_timeout',
    {
      category: 'system',
      requiresAuth: false,
      isExpired: false,
      titleKey: 'onlineImport.errors.networkOrTimeoutTitle',
      actionableHintKey: 'onlineImport.errors.networkOrTimeoutHint',
    },
  ],
  [
    'tool_missing',
    {
      category: 'system',
      requiresAuth: false,
      isExpired: false,
      titleKey: 'onlineImport.errors.toolMissingTitle',
      actionableHintKey: 'onlineImport.errors.toolMissingHint',
    },
  ],
  [
    'already_importing',
    {
      category: 'system',
      requiresAuth: false,
      isExpired: false,
      titleKey: 'onlineImport.errors.alreadyImportingTitle',
      actionableHintKey: 'onlineImport.errors.alreadyImportingHint',
    },
  ],
  [
    'invalid_url',
    {
      category: 'input',
      requiresAuth: false,
      isExpired: false,
      titleKey: 'onlineImport.errors.invalidUrlTitle',
      actionableHintKey: 'onlineImport.errors.invalidUrlHint',
    },
  ],
  [
    'unsupported_host',
    {
      category: 'input',
      requiresAuth: false,
      isExpired: false,
      titleKey: 'onlineImport.errors.unsupportedHostTitle',
      actionableHintKey: 'onlineImport.errors.unsupportedHostHint',
    },
  ],
  [
    'ssrf_blocked',
    {
      category: 'input',
      requiresAuth: false,
      isExpired: false,
      titleKey: 'onlineImport.errors.ssrfBlockedTitle',
      actionableHintKey: 'onlineImport.errors.ssrfBlockedHint',
    },
  ],
  [
    'download_failed',
    {
      category: 'system',
      requiresAuth: false,
      isExpired: false,
      titleKey: 'onlineImport.errors.downloadFailedTitle',
      actionableHintKey: 'onlineImport.errors.downloadFailedHint',
    },
  ],
  [
    'io',
    {
      category: 'system',
      requiresAuth: false,
      isExpired: false,
      titleKey: 'onlineImport.errors.ioTitle',
      actionableHintKey: 'onlineImport.errors.ioHint',
    },
  ],
]);

const UNKNOWN_ERROR_METADATA: ErrorMetadata = {
  category: 'system',
  requiresAuth: false,
  isExpired: false,
  titleKey: 'onlineImport.errors.unknownTitle',
  actionableHintKey: 'onlineImport.errors.unknownHint',
};

const KNOWN_ERROR_CODES = new Set<string>(ERROR_METADATA.keys());

function parseErrorCode(candidate: string): OnlineImportErrorCode {
  if (!KNOWN_ERROR_CODES.has(candidate)) {
    return 'unknown';
  }
  for (const key of ERROR_METADATA.keys()) {
    if (key === candidate) {
      return key;
    }
  }
  return 'unknown';
}

function inferPlatformFromText(
  text: string,
  fallbackPlatform: OnlineVideoPlatform | null,
): OnlineVideoPlatform | null {
  if (fallbackPlatform !== null) {
    return fallbackPlatform;
  }
  const lower = text.toLowerCase();
  if (lower.includes('bilibili') || lower.includes('b23.tv')) {
    return 'bilibili';
  }
  if (lower.includes('youtube') || lower.includes('youtu.be')) {
    return 'youtube';
  }
  return null;
}

export function parseOnlineImportError(
  rawMessage: string,
  fallbackPlatform: OnlineVideoPlatform | null,
): ParsedOnlineImportError {
  const trimmed = rawMessage.trim();
  const match = /^\[([a-z0-9_]+)\]\s*([\s\S]*)$/.exec(trimmed);
  let code = match !== null ? parseErrorCode(match[1]) : 'unknown';
  let detail = match !== null && match[2].trim() !== '' ? match[2].trim() : trimmed;
  // Versions before browser_decryption_failed stored DPAPI failures as
  // browser_locked. Repair the presentation of saved errors on upgrade.
  if (code === 'browser_locked' && /(?:failed to decrypt|cannot decrypt|unable to decrypt|decryption failed)[\s\S]*dpapi/i.test(detail)) {
    code = 'browser_decryption_failed';
    detail = detail.replace(/^Browser cookie database is locked:\s*/i, '');
  }
  const meta = ERROR_METADATA.get(code) ?? UNKNOWN_ERROR_METADATA;

  return {
    code,
    detail,
    category: meta.category,
    requiresAuth: meta.requiresAuth,
    isExpired: meta.isExpired,
    platformHint: inferPlatformFromText(detail, fallbackPlatform),
    titleKey: meta.titleKey,
    actionableHintKey: meta.actionableHintKey,
  };
}

