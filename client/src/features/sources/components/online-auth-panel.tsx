import { useQuery, useQueryClient } from '@tanstack/react-query';
import {
  AlertCircleIcon,
  AlertTriangleIcon,
  CheckCircle2Icon,
  DownloadIcon,
  FileUpIcon,
  GlobeIcon,
  InfoIcon,
  KeyRoundIcon,
  MonitorIcon,
  QrCodeIcon,
  RefreshCwIcon,
  ShieldCheckIcon,
  TerminalIcon,
  Trash2Icon,
  XIcon,
} from 'lucide-react';
import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from 'react';

import {
  cancelBilibiliQrLogin,
  clearPlatformAuth,
  detectOnlineAuthBrowsers,
  getOnlineAuthOverview,
  parseOnlineImportError,
  pollBilibiliQrLogin,
  setPlatformBrowserAuth,
  startBilibiliQrLogin,
  testPlatformAuth,
  uploadCookiesFile,
  type ParsedOnlineImportError,
} from '@/bridge/online-auth';
import type { UnlistenFn } from '@/bridge/runtime';
import {
  cancelToolOperation,
  ensureToolReady,
  subscribeToolProgress,
} from '@/bridge/tools';
import { formatDate, t, useTranslation } from '@/i18n';
import { Alert, AlertDescription, AlertTitle } from '@/shared/components/ui/alert';
import { Badge } from '@/shared/components/ui/badge';
import { Button } from '@/shared/components/ui/button';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/shared/components/ui/dialog';
import { Separator } from '@/shared/components/ui/separator';
import { Spinner } from '@/shared/components/ui/spinner';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/shared/components/ui/tabs';
import { ONLINE_AUTH_BROWSERS, ONLINE_AUTH_OVERVIEW, TOOLS_OVERVIEW } from '@/shared/query-keys';
import { cn } from '@/shared/utils/cn';
import type { BilibiliQrPollStatus } from '@/types/BilibiliQrPollStatus';
import type { BilibiliQrStart } from '@/types/BilibiliQrStart';
import type { DetectedBrowser } from '@/types/DetectedBrowser';
import type { JsRuntimeKind } from '@/types/JsRuntimeKind';
import type { JsRuntimeStatus } from '@/types/JsRuntimeStatus';
import type { OnlineAuthOverview } from '@/types/OnlineAuthOverview';
import type { OnlineAuthStatus } from '@/types/OnlineAuthStatus';
import type { OnlineAuthTestResult } from '@/types/OnlineAuthTestResult';
import type { OnlineVideoPlatform } from '@/types/OnlineVideoPlatform';
import type { PlatformAuthRecord } from '@/types/PlatformAuthRecord';
import type { ToolProgressEvent } from '@/types/ToolProgressEvent';

const QR_POLL_INTERVAL_MS = 2000;

type UploadFeedback =
  | { kind: 'success'; cookieCount: number | null }
  | { kind: 'error'; message: string }
  | null;

function isOnlineVideoPlatform(value: string): value is OnlineVideoPlatform {
  return value === 'youtube' || value === 'bilibili';
}

function isQrPollingActive(status: BilibiliQrPollStatus | null): boolean {
  return status === 'waiting_scan' || status === 'scanned_waiting_confirm';
}

function formatUnixTimestamp(unixSeconds: number | null): string | null {
  if (unixSeconds === null || !Number.isFinite(unixSeconds)) {
    return null;
  }
  return formatDate(new Date(unixSeconds * 1000), {
    dateStyle: 'medium',
    timeStyle: 'short',
  });
}

function formatMethodLabel(record: PlatformAuthRecord): string {
  switch (record.method) {
    case 'none': {
      return t('onlineAuth.method.none');
    }
    case 'browser_cookies': {
      const browserName = record.browser ?? t('onlineAuth.method.browserFallback');
      if (record.profile !== null && record.profile !== '') {
        return t('onlineAuth.method.browserWithProfile', {
          browser: browserName,
          profile: record.profile,
        });
      }
      return t('onlineAuth.method.browser', { browser: browserName });
    }
    case 'cookies_file': {
      if (record.cookie_count !== null) {
        return t('onlineAuth.method.cookiesFileWithCount', { count: record.cookie_count });
      }
      return t('onlineAuth.method.cookiesFile');
    }
    case 'bilibili_qr': {
      return t('onlineAuth.method.bilibiliQr');
    }
  }
}

function formatCountdown(seconds: number): string {
  const clamped = Math.max(0, Math.floor(seconds));
  const mins = Math.floor(clamped / 60);
  const secs = clamped % 60;
  return `${mins}:${secs.toString().padStart(2, '0')}`;
}

function parseTestFailure(
  testResult: OnlineAuthTestResult | null,
  platform: OnlineVideoPlatform,
): ParsedOnlineImportError | null {
  if (testResult === null || testResult.ok) {
    return null;
  }
  const message = testResult.error_message ?? '';
  const raw =
    testResult.error_code !== null ? `[${testResult.error_code}] ${message}` : message;
  return parseOnlineImportError(raw, platform);
}

function StatusBadge({ status }: { status: OnlineAuthStatus }) {
  switch (status) {
    case 'signed_in': {
      return (
        <Badge
          variant="outline"
          className="border-emerald-500/30 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
        >
          <CheckCircle2Icon aria-hidden="true" />
          {t('onlineAuth.status.signedIn')}
        </Badge>
      );
    }
    case 'expired': {
      return (
        <Badge
          variant="outline"
          className="border-amber-500/30 bg-amber-500/15 text-amber-700 dark:text-amber-300"
        >
          <AlertTriangleIcon aria-hidden="true" />
          {t('onlineAuth.status.expired')}
        </Badge>
      );
    }
    case 'error': {
      return (
        <Badge variant="destructive">
          <AlertCircleIcon aria-hidden="true" />
          {t('onlineAuth.status.error')}
        </Badge>
      );
    }
    case 'not_configured': {
      return <Badge variant="secondary">{t('onlineAuth.status.notConfigured')}</Badge>;
    }
  }
}

function TabStatusDot({ status }: { status: OnlineAuthStatus }) {
  if (status === 'signed_in') {
    return <span className="size-1.5 rounded-full bg-emerald-500" aria-hidden="true" />;
  }
  if (status === 'expired') {
    return <span className="size-1.5 rounded-full bg-amber-500" aria-hidden="true" />;
  }
  if (status === 'error') {
    return <span className="size-1.5 rounded-full bg-destructive" aria-hidden="true" />;
  }
  return <span className="size-1.5 rounded-full bg-muted-foreground/40" aria-hidden="true" />;
}

function formatJsRuntimeName(kind: JsRuntimeKind): string {
  switch (kind) {
    case 'deno': {
      return 'Deno';
    }
    case 'node': {
      return 'Node.js';
    }
  }
}

function formatJsRuntimeSource(source: string): string {
  switch (source) {
    case 'configured': {
      return t('onlineAuth.jsRuntime.sourceConfigured');
    }
    case 'bundled': {
      return t('onlineAuth.jsRuntime.sourceBundled');
    }
    case 'managed': {
      return t('onlineAuth.jsRuntime.sourceManaged');
    }
    case 'vendor': {
      return t('onlineAuth.jsRuntime.sourceVendor');
    }
    case 'env_override': {
      return t('onlineAuth.jsRuntime.sourceEnvOverride');
    }
    case 'path': {
      return t('onlineAuth.jsRuntime.sourcePath');
    }
    case 'user_install': {
      return t('onlineAuth.jsRuntime.sourceUserInstall');
    }
    case 'system': {
      return t('onlineAuth.jsRuntime.sourceSystem');
    }
    default: {
      return source;
    }
  }
}

function TestWarningsAlert({ warnings }: { warnings: string[] }) {
  const uniqueWarnings = [...new Set(warnings.filter((item) => item.trim() !== ''))];
  if (uniqueWarnings.length === 0) {
    return null;
  }

  return (
    <Alert className="border-amber-500/30 bg-amber-500/10 py-2 text-amber-800 dark:text-amber-200">
      <AlertTriangleIcon className="size-4 text-amber-600 dark:text-amber-400" aria-hidden="true" />
      <AlertTitle>{t('onlineAuth.testWarningsTitle')}</AlertTitle>
      <AlertDescription className="text-amber-800/90 dark:text-amber-200/90">
        {uniqueWarnings.length === 1 ? (
          uniqueWarnings[0]
        ) : (
          <ul className="list-disc space-y-1 pl-4">
            {uniqueWarnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        )}
      </AlertDescription>
    </Alert>
  );
}

function YoutubeJsRuntimeMissingCard() {
  const queryClient = useQueryClient();
  const [downloading, setDownloading] = useState(false);
  const [progress, setProgress] = useState<ToolProgressEvent | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const unsubPromise = subscribeToolProgress((event: ToolProgressEvent) => {
      if (!active || event.tool !== 'deno') {
        return;
      }
      setProgress(event);
      if (event.state === 'ready') {
        setDownloading(false);
        setDownloadError(null);
        void queryClient.invalidateQueries({ queryKey: ONLINE_AUTH_OVERVIEW });
        void queryClient.invalidateQueries({ queryKey: TOOLS_OVERVIEW });
      } else if (event.state === 'failed' || event.state === 'cancelled') {
        setDownloading(false);
        if (event.error?.message) {
          setDownloadError(event.error.message);
        }
      }
    });
    return () => {
      active = false;
      void unsubPromise.then((unsub: UnlistenFn) => unsub());
    };
  }, [queryClient]);

  const handleDownloadDeno = () => {
    setDownloading(true);
    setDownloadError(null);
    void ensureToolReady('deno')
      .then(() => {
        void queryClient.invalidateQueries({ queryKey: ONLINE_AUTH_OVERVIEW });
        void queryClient.invalidateQueries({ queryKey: TOOLS_OVERVIEW });
      })
      .catch((error: unknown) => {
        setDownloadError(error instanceof Error ? error.message : String(error));
      })
      .finally(() => {
        setDownloading(false);
      });
  };

  return (
    <div className="flex flex-col gap-2 rounded-lg border bg-muted/20 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 text-xs font-semibold">
          <TerminalIcon className="size-3.5 text-muted-foreground" aria-hidden="true" />
          <span>{t('onlineAuth.jsRuntime.title')}</span>
        </div>
        <div className="flex items-center gap-2">
          <Badge
            variant="outline"
            className="border-amber-500/30 bg-amber-500/15 text-amber-700 dark:text-amber-300"
          >
            <AlertTriangleIcon aria-hidden="true" />
            {t('onlineAuth.jsRuntime.statusMissing')}
          </Badge>
          {downloading ? (
            <Button
              size="xs"
              variant="outline"
              onClick={() => void cancelToolOperation('deno')}
            >
              <XIcon className="size-3" aria-hidden="true" />
              {t('common.actions.cancel')}
            </Button>
          ) : (
            <Button size="xs" variant="secondary" onClick={handleDownloadDeno}>
              <DownloadIcon className="size-3" aria-hidden="true" />
              {t('onlineAuth.jsRuntime.downloadDeno')}
            </Button>
          )}
        </div>
      </div>

      {downloading && progress !== null ? (
        <div className="flex items-center gap-2 text-xs text-muted-foreground">
          <Spinner className="size-3.5" />
          <span>
            {progress.message ?? t(`tools.state.${progress.state}`)}
            {progress.percent !== null ? ` (${Math.round(progress.percent)}%)` : ''}
          </span>
        </div>
      ) : null}

      <Alert className="border-amber-500/30 bg-amber-500/10 py-2 text-amber-800 dark:text-amber-200">
        <AlertTriangleIcon
          className="size-4 text-amber-600 dark:text-amber-400"
          aria-hidden="true"
        />
        <AlertTitle>{t('onlineAuth.jsRuntime.missingTitle')}</AlertTitle>
        <AlertDescription className="text-amber-800/90 dark:text-amber-200/90">
          {downloadError ?? t('onlineAuth.jsRuntime.missingDescription')}
        </AlertDescription>
      </Alert>
    </div>
  );
}

function YoutubeJsRuntimeStatusBadge({ outdated }: { outdated: boolean }) {
  if (outdated) {
    return (
      <Badge
        variant="outline"
        className="border-amber-500/30 bg-amber-500/15 text-amber-700 dark:text-amber-300"
      >
        <AlertTriangleIcon aria-hidden="true" />
        {t('onlineAuth.jsRuntime.statusOutdated')}
      </Badge>
    );
  }
  return (
    <Badge
      variant="outline"
      className="border-emerald-500/30 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
    >
      <CheckCircle2Icon aria-hidden="true" />
      {t('onlineAuth.jsRuntime.statusAvailable')}
    </Badge>
  );
}

function YoutubeJsRuntimeSection({ status }: { status: JsRuntimeStatus }) {
  const { available, selected, warning } = status;
  if (!available || selected === null) {
    return <YoutubeJsRuntimeMissingCard />;
  }

  const trimmedWarning = warning?.trim() ?? '';
  const showWarning = !selected.meets_recommended_version || trimmedWarning !== '';
  const warningText =
    trimmedWarning !== '' ? trimmedWarning : t('onlineAuth.jsRuntime.outdatedFallback');

  return (
    <div className="flex flex-col gap-2 rounded-lg border bg-muted/20 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          <TerminalIcon className="size-3.5 text-muted-foreground" aria-hidden="true" />
          <span className="font-semibold">{t('onlineAuth.jsRuntime.title')}</span>
          <span className="text-muted-foreground">·</span>
          <span className="font-medium text-foreground">{formatJsRuntimeName(selected.kind)}</span>
          {selected.version !== null && selected.version !== '' && (
            <span className="font-mono text-muted-foreground">{selected.version}</span>
          )}
          <Badge variant="secondary">{formatJsRuntimeSource(selected.source)}</Badge>
        </div>

        <YoutubeJsRuntimeStatusBadge outdated={showWarning} />
      </div>

      {showWarning && (
        <Alert className="border-amber-500/30 bg-amber-500/10 py-2 text-amber-800 dark:text-amber-200">
          <AlertTriangleIcon
            className="size-4 text-amber-600 dark:text-amber-400"
            aria-hidden="true"
          />
          <AlertTitle>{t('onlineAuth.jsRuntime.warningTitle')}</AlertTitle>
          <AlertDescription className="text-amber-800/90 dark:text-amber-200/90">
            {warningText}
          </AlertDescription>
        </Alert>
      )}
    </div>
  );
}

function PlatformStatusAlerts({
  record,
  testResult,
}: {
  record: PlatformAuthRecord;
  testResult: OnlineAuthTestResult | null;
}) {
  const parsedTestError = parseTestFailure(testResult, record.platform);
  const savedError = record.status === 'error' && record.last_error_code !== null
    ? parseOnlineImportError(`[${record.last_error_code}] ${record.last_error_message ?? ''}`, record.platform)
    : null;
  const displayError = parsedTestError ?? (savedError !== null && savedError.code !== 'unknown' ? savedError : null);

  return (
    <>
      {record.status === 'expired' && (
        <p className="text-xs text-amber-700 dark:text-amber-300">
          {t('onlineAuth.expiredPrompt')}
        </p>
      )}

      {record.status === 'error' && record.last_error_message !== null && displayError?.code !== 'browser_decryption_failed' && (
        <p className="text-xs text-destructive">{record.last_error_message}</p>
      )}

      {testResult !== null && testResult.ok && (
        <Alert className="py-2">
          <CheckCircle2Icon className="size-4" aria-hidden="true" />
          <AlertTitle>{t('onlineAuth.testSuccessTitle')}</AlertTitle>
          <AlertDescription>{t('onlineAuth.testSuccessDescription')}</AlertDescription>
        </Alert>
      )}

      {displayError !== null && (
        <Alert variant="destructive" className="py-2">
          <AlertCircleIcon className="size-4" aria-hidden="true" />
          <AlertTitle>{t(displayError.titleKey)}</AlertTitle>
          <AlertDescription>{t(displayError.actionableHintKey)}</AlertDescription>
        </Alert>
      )}

      {testResult !== null && <TestWarningsAlert warnings={testResult.warnings} />}
    </>
  );
}

function PlatformStatusHeader({
  record,
  busy,
  testing,
  testResult,
  onTest,
  onClear,
}: {
  record: PlatformAuthRecord;
  busy: boolean;
  testing: boolean;
  testResult: OnlineAuthTestResult | null;
  onTest: () => void;
  onClear: () => void;
}) {
  const verifiedText = formatUnixTimestamp(record.verified_at_unix);
  const hasConfig = record.method !== 'none';

  return (
    <div className="flex flex-col gap-3 rounded-lg border bg-muted/30 p-3">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex flex-col gap-1">
          <div className="flex flex-wrap items-center gap-2">
            <StatusBadge status={record.status} />
            <span className="text-xs font-medium text-foreground">{formatMethodLabel(record)}</span>
          </div>
          {record.account_label !== null && record.account_label !== '' && (
            <p className="text-xs text-muted-foreground">
              {t('onlineAuth.accountLabel', { account: record.account_label })}
            </p>
          )}
          {verifiedText !== null && (
            <p className="text-[11px] text-muted-foreground">
              {t('onlineAuth.verifiedAt', { time: verifiedText })}
            </p>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={busy || !hasConfig}
            onClick={onTest}
          >
            {testing ? <Spinner className="size-3.5" /> : <ShieldCheckIcon aria-hidden="true" />}
            {t('onlineAuth.actions.test')}
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            disabled={busy || !hasConfig}
            onClick={onClear}
          >
            <Trash2Icon aria-hidden="true" />
            {t('onlineAuth.actions.clear')}
          </Button>
        </div>
      </div>

      <PlatformStatusAlerts record={record} testResult={testResult} />
    </div>
  );
}

function BrowserItemCard({
  browser,
  record,
  busy,
  onSelect,
}: {
  browser: DetectedBrowser;
  record: PlatformAuthRecord;
  busy: boolean;
  onSelect: (browserId: string, profileId: string | null) => void;
}) {
  const isSelectedBrowser = record.method === 'browser_cookies' && record.browser === browser.id;
  const isDefaultSelected = isSelectedBrowser && record.profile === null;

  return (
    <div className="flex flex-col gap-2 rounded-md border bg-background/60 p-2.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium">{browser.display_name}</span>
        {browser.profiles.length === 0 && (
          <Button
            type="button"
            size="sm"
            variant={isDefaultSelected ? 'default' : 'outline'}
            disabled={busy}
            onClick={() => onSelect(browser.id, null)}
          >
            {isDefaultSelected
              ? t('onlineAuth.browser.selected')
              : t('onlineAuth.browser.useBrowser')}
          </Button>
        )}
      </div>

      {browser.profiles.length > 0 && (
        <div className="flex flex-wrap gap-1.5">
          {browser.profiles.map((profile) => {
            const isSelected = isSelectedBrowser && record.profile === profile.id;
            return (
              <Button
                key={`${browser.id}:${profile.id}`}
                type="button"
                size="sm"
                variant={isSelected ? 'default' : 'outline'}
                disabled={busy}
                onClick={() => onSelect(browser.id, profile.id)}
              >
                {profile.display_name}
              </Button>
            );
          })}
        </div>
      )}

      {browser.note !== null && browser.note !== '' && (
        <p className="text-[11px] text-muted-foreground">{browser.note.includes('App-Bound Encryption')
          ? t('onlineAuth.browser.chromiumWindowsHint')
          : browser.note}</p>
      )}
    </div>
  );
}

function BrowserCookiesSection({
  platform,
  record,
  supported,
  browsers,
  loadingBrowsers,
  busy,
  onRefresh,
  onSelectBrowser,
}: {
  platform: OnlineVideoPlatform;
  record: PlatformAuthRecord;
  supported: boolean;
  browsers: DetectedBrowser[];
  loadingBrowsers: boolean;
  busy: boolean;
  onRefresh: () => void;
  onSelectBrowser: (browserId: string, profileId: string | null) => void;
}) {
  if (!supported) {
    return (
      <div className="flex flex-col gap-1.5 rounded-lg border border-dashed bg-muted/20 p-3">
        <div className="flex items-center gap-1.5 text-xs font-medium">
          <MonitorIcon className="size-3.5 text-muted-foreground" aria-hidden="true" />
          {t('onlineAuth.browser.title')}
        </div>
        <p className="text-xs text-muted-foreground">
          {platform === 'bilibili'
            ? t('onlineAuth.browser.webUnsupportedBilibili')
            : t('onlineAuth.browser.webUnsupportedYoutube')}
        </p>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-2.5">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <GlobeIcon className="size-3.5 text-muted-foreground" aria-hidden="true" />
          <h4 className="text-xs font-semibold">{t('onlineAuth.browser.title')}</h4>
        </div>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          disabled={loadingBrowsers || busy}
          onClick={onRefresh}
        >
          <RefreshCwIcon
            className={cn('size-3.5', loadingBrowsers && 'animate-spin')}
            aria-hidden="true"
          />
          {t('onlineAuth.browser.refresh')}
        </Button>
      </div>

      <p className="text-xs text-muted-foreground">{t('onlineAuth.browser.description')}</p>

      {loadingBrowsers && (
        <div className="flex items-center gap-2 py-2 text-xs text-muted-foreground">
          <Spinner className="size-3.5" />
          {t('onlineAuth.browser.detecting')}
        </div>
      )}

      {!loadingBrowsers && browsers.length === 0 && (
        <p className="rounded-md border border-dashed p-3 text-xs text-muted-foreground">
          {t('onlineAuth.browser.noneDetected')}
        </p>
      )}

      {!loadingBrowsers && browsers.length > 0 && (
        <div className="flex flex-col gap-2">
          {browsers.map((browser) => (
            <BrowserItemCard
              key={browser.id}
              browser={browser}
              record={record}
              busy={busy}
              onSelect={onSelectBrowser}
            />
          ))}
        </div>
      )}
    </div>
  );
}

function CookiesUploadAlert({ feedback }: { feedback: UploadFeedback }) {
  if (feedback === null) {
    return null;
  }
  if (feedback.kind === 'success') {
    return (
      <Alert className="py-2">
        <CheckCircle2Icon className="size-4" aria-hidden="true" />
        <AlertTitle>{t('onlineAuth.cookiesFile.successTitle')}</AlertTitle>
        <AlertDescription>
          {feedback.cookieCount !== null
            ? t('onlineAuth.cookiesFile.successWithCount', { count: feedback.cookieCount })
            : t('onlineAuth.cookiesFile.successGeneric')}
        </AlertDescription>
      </Alert>
    );
  }
  return (
    <Alert variant="destructive" className="py-2">
      <AlertCircleIcon className="size-4" aria-hidden="true" />
      <AlertTitle>{t('onlineAuth.cookiesFile.errorTitle')}</AlertTitle>
      <AlertDescription>{feedback.message}</AlertDescription>
    </Alert>
  );
}

function CookiesFileSection({
  platform,
  busy,
  feedback,
  onFileSelected,
}: {
  platform: OnlineVideoPlatform;
  busy: boolean;
  feedback: UploadFeedback;
  onFileSelected: (file: File) => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const handleInputChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.item(0) ?? null;
    event.target.value = '';
    if (file !== null) {
      onFileSelected(file);
    }
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    if (!busy) {
      setDragging(true);
    }
  };

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    if (busy) {
      return;
    }
    const file = event.dataTransfer.files.item(0);
    if (file !== null) {
      onFileSelected(file);
    }
  };

  return (
    <div className="flex flex-col gap-2.5">
      <div className="flex items-center gap-1.5">
        <FileUpIcon className="size-3.5 text-muted-foreground" aria-hidden="true" />
        <h4 className="text-xs font-semibold">{t('onlineAuth.cookiesFile.title')}</h4>
      </div>
      <p className="text-xs text-muted-foreground">
        {platform === 'bilibili'
          ? t('onlineAuth.cookiesFile.descriptionBilibili')
          : t('onlineAuth.cookiesFile.descriptionYoutube')}
      </p>

      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={cn(
          'flex flex-col items-center justify-center gap-2 rounded-lg border-2 border-dashed p-4 text-center transition-colors',
          dragging ? 'border-primary bg-primary/5' : 'border-border bg-muted/20',
        )}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".txt,text/plain"
          className="sr-only"
          disabled={busy}
          onChange={handleInputChange}
        />
        <FileUpIcon className="size-5 text-muted-foreground" aria-hidden="true" />
        <p className="text-xs text-muted-foreground">{t('onlineAuth.cookiesFile.dropHint')}</p>
        <Button
          type="button"
          variant="outline"
          size="sm"
          disabled={busy}
          onClick={() => inputRef.current?.click()}
        >
          {t('onlineAuth.cookiesFile.chooseFile')}
        </Button>
        <p className="text-[11px] text-muted-foreground">
          {t('onlineAuth.cookiesFile.privacyNote')}
        </p>
      </div>

      <CookiesUploadAlert feedback={feedback} />
    </div>
  );
}

function BilibiliQrStatusPill({
  status,
  secondsLeft,
}: {
  status: BilibiliQrPollStatus;
  secondsLeft: number;
}) {
  switch (status) {
    case 'waiting_scan': {
      return (
        <Badge variant="secondary">
          <Spinner className="size-3" />
          {t('onlineAuth.bilibiliQr.statusWaiting', { time: formatCountdown(secondsLeft) })}
        </Badge>
      );
    }
    case 'scanned_waiting_confirm': {
      return (
        <Badge
          variant="outline"
          className="border-amber-500/30 bg-amber-500/15 text-amber-700 dark:text-amber-300"
        >
          <Spinner className="size-3" />
          {t('onlineAuth.bilibiliQr.statusScanned')}
        </Badge>
      );
    }
    case 'confirmed': {
      return (
        <Badge
          variant="outline"
          className="border-emerald-500/30 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
        >
          <CheckCircle2Icon aria-hidden="true" />
          {t('onlineAuth.bilibiliQr.statusConfirmed')}
        </Badge>
      );
    }
    case 'expired': {
      return (
        <Badge variant="destructive">
          <AlertTriangleIcon aria-hidden="true" />
          {t('onlineAuth.bilibiliQr.statusExpired')}
        </Badge>
      );
    }
    case 'cancelled': {
      return <Badge variant="secondary">{t('onlineAuth.bilibiliQr.statusCancelled')}</Badge>;
    }
    case 'error': {
      return (
        <Badge variant="destructive">
          <AlertCircleIcon aria-hidden="true" />
          {t('onlineAuth.bilibiliQr.statusError')}
        </Badge>
      );
    }
  }
}

function BilibiliQrActiveCard({
  session,
  pollStatus,
  pollMessage,
  secondsLeft,
  starting,
  onCancel,
  onRegenerate,
}: {
  session: BilibiliQrStart;
  pollStatus: BilibiliQrPollStatus | null;
  pollMessage: string | null;
  secondsLeft: number;
  starting: boolean;
  onCancel: () => void;
  onRegenerate: () => void;
}) {
  const polling = isQrPollingActive(pollStatus);
  const dimmed = !polling && pollStatus !== 'confirmed';

  return (
    <div className="flex flex-col items-center gap-2.5 rounded-md border bg-background/80 p-3">
      {session.qr_svg !== null && session.qr_svg !== '' && (
        <img
          src={`data:image/svg+xml;utf8,${encodeURIComponent(session.qr_svg)}`}
          alt={t('onlineAuth.bilibiliQr.qrAlt')}
          className={cn('size-44 rounded-md bg-white p-2 shadow-xs', dimmed && 'opacity-45')}
        />
      )}

      {pollStatus !== null && (
        <BilibiliQrStatusPill status={pollStatus} secondsLeft={secondsLeft} />
      )}

      {pollMessage !== null && (
        <p className="text-center text-xs text-muted-foreground">{pollMessage}</p>
      )}

      <div className="flex items-center gap-2">
        {polling ? (
          <Button type="button" variant="outline" size="sm" onClick={onCancel}>
            <XIcon aria-hidden="true" />
            {t('common.actions.cancel')}
          </Button>
        ) : (
          <Button type="button" size="sm" disabled={starting} onClick={onRegenerate}>
            {starting ? <Spinner className="size-3.5" /> : <RefreshCwIcon aria-hidden="true" />}
            {t('onlineAuth.bilibiliQr.regenerateButton')}
          </Button>
        )}
      </div>
    </div>
  );
}

function BilibiliQrSection({
  supported,
  onConfirmed,
}: {
  supported: boolean;
  onConfirmed: (record: PlatformAuthRecord) => void;
}) {
  const [session, setSession] = useState<BilibiliQrStart | null>(null);
  const [pollStatus, setPollStatus] = useState<BilibiliQrPollStatus | null>(null);
  const [pollMessage, setPollMessage] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [secondsLeft, setSecondsLeft] = useState(0);

  const activeSessionRef = useRef<string | null>(null);
  const onConfirmedRef = useRef(onConfirmed);
  onConfirmedRef.current = onConfirmed;

  useEffect(() => {
    activeSessionRef.current =
      session !== null && isQrPollingActive(pollStatus) ? session.session_id : null;
  }, [session, pollStatus]);

  useEffect(() => {
    return () => {
      const pendingId = activeSessionRef.current;
      if (pendingId !== null) {
        void cancelBilibiliQrLogin(pendingId).catch(() => {});
      }
    };
  }, []);

  useEffect(() => {
    if (session === null || !isQrPollingActive(pollStatus)) {
      return undefined;
    }

    const updateRemaining = () => {
      setSecondsLeft(Math.max(0, session.expires_at_unix - Math.floor(Date.now() / 1000)));
    };

    updateRemaining();
    const timer = window.setInterval(updateRemaining, 1000);
    return () => window.clearInterval(timer);
  }, [session, pollStatus]);

  useEffect(() => {
    if (session === null || !isQrPollingActive(pollStatus)) {
      return undefined;
    }

    let cancelled = false;
    const sessionId = session.session_id;

    const pollOnce = async () => {
      try {
        const result = await pollBilibiliQrLogin(sessionId);
        if (cancelled) {
          return;
        }
        setPollStatus(result.status);
        setPollMessage(result.message !== '' ? result.message : null);
        if (result.status === 'confirmed' && result.record !== null) {
          onConfirmedRef.current(result.record);
        }
      } catch (error) {
        if (cancelled) {
          return;
        }
        setPollStatus('error');
        setErrorMessage(error instanceof Error ? error.message : String(error));
      }
    };

    const interval = window.setInterval(() => {
      void pollOnce();
    }, QR_POLL_INTERVAL_MS);

    return () => {
      cancelled = true;
      window.clearInterval(interval);
    };
  }, [session, pollStatus]);

  if (!supported) {
    return null;
  }

  const handleStartQr = async () => {
    if (starting) {
      return;
    }
    const previousId = activeSessionRef.current;
    if (previousId !== null) {
      void cancelBilibiliQrLogin(previousId).catch(() => {});
    }

    setStarting(true);
    setErrorMessage(null);
    setPollMessage(null);

    try {
      const started = await startBilibiliQrLogin();
      setSession(started);
      setPollStatus('waiting_scan');
      setSecondsLeft(Math.max(0, started.expires_at_unix - Math.floor(Date.now() / 1000)));
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : String(error));
    } finally {
      setStarting(false);
    }
  };

  const handleCancelQr = async () => {
    const currentId = session?.session_id ?? null;
    setPollStatus('cancelled');
    if (currentId !== null) {
      await cancelBilibiliQrLogin(currentId).catch(() => {});
    }
  };

  return (
    <div className="flex flex-col gap-3 rounded-lg border bg-muted/20 p-3">
      <div className="flex flex-col gap-0.5">
        <div className="flex items-center gap-1.5">
          <QrCodeIcon className="size-4 text-primary" aria-hidden="true" />
          <h4 className="text-xs font-semibold">{t('onlineAuth.bilibiliQr.title')}</h4>
          <Badge variant="secondary">{t('onlineAuth.bilibiliQr.recommendedBadge')}</Badge>
        </div>
        <p className="text-xs text-muted-foreground">{t('onlineAuth.bilibiliQr.description')}</p>
      </div>

      {session === null ? (
        <div>
          <Button
            type="button"
            size="sm"
            disabled={starting}
            onClick={() => {
              void handleStartQr();
            }}
          >
            {starting ? <Spinner className="size-3.5" /> : <QrCodeIcon aria-hidden="true" />}
            {t('onlineAuth.bilibiliQr.generateButton')}
          </Button>
        </div>
      ) : (
        <BilibiliQrActiveCard
          session={session}
          pollStatus={pollStatus}
          pollMessage={pollMessage}
          secondsLeft={secondsLeft}
          starting={starting}
          onCancel={() => {
            void handleCancelQr();
          }}
          onRegenerate={() => {
            void handleStartQr();
          }}
        />
      )}

      {errorMessage !== null && (
        <Alert variant="destructive" className="py-2">
          <AlertCircleIcon className="size-4" aria-hidden="true" />
          <AlertTitle>{t('onlineAuth.bilibiliQr.errorTitle')}</AlertTitle>
          <AlertDescription>{errorMessage}</AlertDescription>
        </Alert>
      )}
    </div>
  );
}

type PlatformTabProps = {
  overview: OnlineAuthOverview;
  browsers: DetectedBrowser[];
  loadingBrowsers: boolean;
  busyPlatform: OnlineVideoPlatform | null;
  testingPlatform: OnlineVideoPlatform | null;
  testResults: Partial<Record<OnlineVideoPlatform, OnlineAuthTestResult>>;
  uploadFeedback: Partial<Record<OnlineVideoPlatform, UploadFeedback>>;
  onRefreshBrowsers: () => void;
  onSelectBrowser: (
    platform: OnlineVideoPlatform,
    browserId: string,
    profileId: string | null,
  ) => void;
  onUploadFile: (platform: OnlineVideoPlatform, file: File) => void;
  onTest: (platform: OnlineVideoPlatform) => void;
  onClear: (platform: OnlineVideoPlatform) => void;
  onBilibiliQrConfirmed: (record: PlatformAuthRecord) => void;
};

function OnlineAuthTabsView({
  activePlatform,
  onPlatformChange,
  tabProps,
}: {
  activePlatform: OnlineVideoPlatform;
  onPlatformChange: (platform: OnlineVideoPlatform) => void;
  tabProps: PlatformTabProps;
}) {
  const { youtube, bilibili, capabilities } = tabProps.overview;

  return (
    <Tabs
      value={activePlatform}
      onValueChange={(value) => {
        if (isOnlineVideoPlatform(value)) {
          onPlatformChange(value);
        }
      }}
    >
      <TabsList className="grid w-full grid-cols-2">
        <TabsTrigger value="youtube" className="gap-2">
          <TabStatusDot status={youtube.status} />
          {t('onlineImport.platformYoutube')}
        </TabsTrigger>
        <TabsTrigger value="bilibili" className="gap-2">
          <TabStatusDot status={bilibili.status} />
          {t('onlineImport.platformBilibili')}
        </TabsTrigger>
      </TabsList>

      <TabsContent value="youtube" className="mt-3 flex flex-col gap-4">
        <PlatformStatusHeader
          record={youtube}
          busy={tabProps.busyPlatform === 'youtube'}
          testing={tabProps.testingPlatform === 'youtube'}
          testResult={tabProps.testResults.youtube ?? null}
          onTest={() => tabProps.onTest('youtube')}
          onClear={() => tabProps.onClear('youtube')}
        />

        <YoutubeJsRuntimeSection status={capabilities.js_runtime} />

        <Alert className="py-2.5">
          <InfoIcon className="size-4" aria-hidden="true" />
          <AlertTitle>{t('onlineAuth.youtubeNotice.title')}</AlertTitle>
          <AlertDescription>{t('onlineAuth.youtubeNotice.description')}</AlertDescription>
        </Alert>

        <BrowserCookiesSection
          platform="youtube"
          record={youtube}
          supported={capabilities.browser_cookies_supported}
          browsers={tabProps.browsers}
          loadingBrowsers={tabProps.loadingBrowsers}
          busy={tabProps.busyPlatform === 'youtube'}
          onRefresh={tabProps.onRefreshBrowsers}
          onSelectBrowser={(browserId, profileId) =>
            tabProps.onSelectBrowser('youtube', browserId, profileId)
          }
        />

        <Separator />

        <CookiesFileSection
          platform="youtube"
          busy={tabProps.busyPlatform === 'youtube'}
          feedback={tabProps.uploadFeedback.youtube ?? null}
          onFileSelected={(file) => tabProps.onUploadFile('youtube', file)}
        />
      </TabsContent>

      <TabsContent value="bilibili" className="mt-3 flex flex-col gap-4">
        <PlatformStatusHeader
          record={bilibili}
          busy={tabProps.busyPlatform === 'bilibili'}
          testing={tabProps.testingPlatform === 'bilibili'}
          testResult={tabProps.testResults.bilibili ?? null}
          onTest={() => tabProps.onTest('bilibili')}
          onClear={() => tabProps.onClear('bilibili')}
        />

        <BilibiliQrSection
          supported={capabilities.bilibili_qr_supported}
          onConfirmed={tabProps.onBilibiliQrConfirmed}
        />

        <Separator />

        <BrowserCookiesSection
          platform="bilibili"
          record={bilibili}
          supported={capabilities.browser_cookies_supported}
          browsers={tabProps.browsers}
          loadingBrowsers={tabProps.loadingBrowsers}
          busy={tabProps.busyPlatform === 'bilibili'}
          onRefresh={tabProps.onRefreshBrowsers}
          onSelectBrowser={(browserId, profileId) =>
            tabProps.onSelectBrowser('bilibili', browserId, profileId)
          }
        />

        <Separator />

        <CookiesFileSection
          platform="bilibili"
          busy={tabProps.busyPlatform === 'bilibili'}
          feedback={tabProps.uploadFeedback.bilibili ?? null}
          onFileSelected={(file) => tabProps.onUploadFile('bilibili', file)}
        />
      </TabsContent>
    </Tabs>
  );
}

export function OnlineAuthPanel({
  initialPlatform = 'youtube',
  onAuthChanged,
  compact = false,
}: {
  initialPlatform?: OnlineVideoPlatform;
  onAuthChanged?: (platform: OnlineVideoPlatform, record: PlatformAuthRecord) => void;
  compact?: boolean;
}) {
  useTranslation();
  const queryClient = useQueryClient();

  const [activePlatform, setActivePlatform] = useState<OnlineVideoPlatform>(initialPlatform);
  const [busyPlatform, setBusyPlatform] = useState<OnlineVideoPlatform | null>(null);
  const [testingPlatform, setTestingPlatform] = useState<OnlineVideoPlatform | null>(null);
  const [testResults, setTestResults] = useState<
    Partial<Record<OnlineVideoPlatform, OnlineAuthTestResult>>
  >({});
  const [uploadFeedback, setUploadFeedback] = useState<
    Partial<Record<OnlineVideoPlatform, UploadFeedback>>
  >({});
  const [actionError, setActionError] = useState<string | null>(null);

  useEffect(() => {
    setActivePlatform(initialPlatform);
  }, [initialPlatform]);

  const overviewQuery = useQuery({
    queryKey: ONLINE_AUTH_OVERVIEW,
    queryFn: getOnlineAuthOverview,
  });

  const browserSupported = overviewQuery.data?.capabilities.browser_cookies_supported === true;

  const browsersQuery = useQuery({
    queryKey: ONLINE_AUTH_BROWSERS,
    queryFn: detectOnlineAuthBrowsers,
    enabled: browserSupported,
  });

  const notifyRecordChange = (platform: OnlineVideoPlatform, record: PlatformAuthRecord) => {
    void queryClient.invalidateQueries({ queryKey: ONLINE_AUTH_OVERVIEW });
    onAuthChanged?.(platform, record);
  };

  const handleSelectBrowser = async (
    platform: OnlineVideoPlatform,
    browserId: string,
    profileId: string | null,
  ) => {
    setBusyPlatform(platform);
    setActionError(null);
    setTestResults((prev) => ({ ...prev, [platform]: undefined }));

    try {
      const record = await setPlatformBrowserAuth(platform, browserId, profileId);
      notifyRecordChange(platform, record);
    } catch (error) {
      setActionError(error instanceof Error ? error.message : String(error));
    } finally {
      setBusyPlatform(null);
    }
  };

  const handleUploadFile = async (platform: OnlineVideoPlatform, file: File) => {
    setBusyPlatform(platform);
    setActionError(null);
    setTestResults((prev) => ({ ...prev, [platform]: undefined }));

    try {
      const record = await uploadCookiesFile(platform, file);
      setUploadFeedback((prev) => ({
        ...prev,
        [platform]: { kind: 'success', cookieCount: record.cookie_count },
      }));
      notifyRecordChange(platform, record);
    } catch (error) {
      const raw = error instanceof Error ? error.message : String(error);
      const parsed = parseOnlineImportError(raw, platform);
      setUploadFeedback((prev) => ({
        ...prev,
        [platform]: {
          kind: 'error',
          message: parsed.code === 'unknown' ? raw : t(parsed.actionableHintKey),
        },
      }));
    } finally {
      setBusyPlatform(null);
    }
  };

  const handleTest = async (platform: OnlineVideoPlatform) => {
    setBusyPlatform(platform);
    setTestingPlatform(platform);
    setActionError(null);

    try {
      const result = await testPlatformAuth(platform);
      setTestResults((prev) => ({ ...prev, [platform]: result }));
      notifyRecordChange(platform, result.record);
    } catch (error) {
      setActionError(error instanceof Error ? error.message : String(error));
    } finally {
      setBusyPlatform(null);
      setTestingPlatform(null);
    }
  };

  const handleClear = async (platform: OnlineVideoPlatform) => {
    setBusyPlatform(platform);
    setActionError(null);
    setTestResults((prev) => ({ ...prev, [platform]: undefined }));
    setUploadFeedback((prev) => ({ ...prev, [platform]: null }));

    try {
      const record = await clearPlatformAuth(platform);
      notifyRecordChange(platform, record);
    } catch (error) {
      setActionError(error instanceof Error ? error.message : String(error));
    } finally {
      setBusyPlatform(null);
    }
  };

  if (overviewQuery.isLoading) {
    return (
      <div className="flex items-center gap-2 py-6 text-xs text-muted-foreground">
        <Spinner className="size-4" />
        {t('onlineAuth.loading')}
      </div>
    );
  }

  if (overviewQuery.isError || overviewQuery.data === undefined) {
    const loadErrorText =
      overviewQuery.error instanceof Error
        ? overviewQuery.error.message
        : t('onlineAuth.loadErrorDescription');
    return (
      <Alert variant="destructive">
        <AlertCircleIcon className="size-4" aria-hidden="true" />
        <AlertTitle>{t('onlineAuth.loadErrorTitle')}</AlertTitle>
        <AlertDescription className="flex flex-col gap-2">
          <span>{loadErrorText}</span>
          <div>
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => {
                void overviewQuery.refetch();
              }}
            >
              <RefreshCwIcon aria-hidden="true" />
              {t('onlineImport.retry')}
            </Button>
          </div>
        </AlertDescription>
      </Alert>
    );
  }

  return (
    <div className={cn('flex flex-col', compact ? 'gap-3' : 'gap-4')}>
      {actionError !== null && (
        <Alert variant="destructive" className="py-2">
          <AlertCircleIcon className="size-4" aria-hidden="true" />
          <AlertTitle>{t('onlineAuth.actionErrorTitle')}</AlertTitle>
          <AlertDescription>{actionError}</AlertDescription>
        </Alert>
      )}

      <OnlineAuthTabsView
        activePlatform={activePlatform}
        onPlatformChange={setActivePlatform}
        tabProps={{
          overview: overviewQuery.data,
          browsers: browsersQuery.data ?? [],
          loadingBrowsers: browsersQuery.isFetching,
          busyPlatform,
          testingPlatform,
          testResults,
          uploadFeedback,
          onRefreshBrowsers: () => {
            void browsersQuery.refetch();
          },
          onSelectBrowser: (platform, browserId, profileId) => {
            void handleSelectBrowser(platform, browserId, profileId);
          },
          onUploadFile: (platform, file) => {
            void handleUploadFile(platform, file);
          },
          onTest: (platform) => {
            void handleTest(platform);
          },
          onClear: (platform) => {
            void handleClear(platform);
          },
          onBilibiliQrConfirmed: (record) => notifyRecordChange('bilibili', record),
        }}
      />
    </div>
  );
}

export function OnlineAuthDialog({
  open,
  onOpenChange,
  initialPlatform = 'youtube',
  onAuthChanged,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  initialPlatform?: OnlineVideoPlatform;
  onAuthChanged?: (platform: OnlineVideoPlatform, record: PlatformAuthRecord) => void;
}) {
  useTranslation();

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-h-[85vh] overflow-y-auto sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <KeyRoundIcon className="size-4" aria-hidden="true" />
            {t('onlineAuth.dialogTitle')}
          </DialogTitle>
          <DialogDescription>{t('onlineAuth.dialogDescription')}</DialogDescription>
        </DialogHeader>

        <OnlineAuthPanel initialPlatform={initialPlatform} onAuthChanged={onAuthChanged} />
      </DialogContent>
    </Dialog>
  );
}
