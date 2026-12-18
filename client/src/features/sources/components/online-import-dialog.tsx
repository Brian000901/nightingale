import { useQuery, useQueryClient } from '@tanstack/react-query';
import {
  AlertCircleIcon,
  AlertTriangleIcon,
  CheckCircle2Icon,
  ChevronDownIcon,
  ChevronUpIcon,
  DownloadIcon,
  GlobeIcon,
  InfoIcon,
  KeyRoundIcon,
  RefreshCwIcon,
} from 'lucide-react';
import prettyBytes from 'pretty-bytes';
import { useEffect, useState, type FormEvent } from 'react';

import {
  getOnlineAuthOverview,
  parseOnlineImportError,
  type ParsedOnlineImportError,
} from '@/bridge/online-auth';
import { importOnlineSong, listenOnlineImportProgress } from '@/bridge/online-import';
import { listenToolProgress } from '@/bridge/tools';
import { BlockingToolProgressCard, isToolProgressActive } from '@/features/settings/components/tool-bootstrap-indicator';
import { useDialog } from '@/features/menu/hooks/use-dialog';
import { t, useTranslation } from '@/i18n';
import { Alert, AlertDescription, AlertTitle } from '@/shared/components/ui/alert';
import { Badge } from '@/shared/components/ui/badge';
import { Button } from '@/shared/components/ui/button';
import { Checkbox } from '@/shared/components/ui/checkbox';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/shared/components/ui/dialog';
import { Input } from '@/shared/components/ui/input';
import { Label } from '@/shared/components/ui/label';
import { Progress } from '@/shared/components/ui/progress';
import { Spinner } from '@/shared/components/ui/spinner';
import {
  ANALYSIS_QUEUE,
  MENU,
  ONLINE_AUTH_OVERVIEW,
  SONGS,
  SONGS_META,
} from '@/shared/query-keys';
import { cn } from '@/shared/utils/cn';
import type { JsRuntimeStatus } from '@/types/JsRuntimeStatus';
import type { OnlineAuthOverview } from '@/types/OnlineAuthOverview';
import type { OnlineAuthStatus } from '@/types/OnlineAuthStatus';
import type { OnlineImportProgress } from '@/types/OnlineImportProgress';
import type { OnlineImportResult } from '@/types/OnlineImportResult';
import type { OnlineVideoPlatform } from '@/types/OnlineVideoPlatform';
import type { ToolProgressEvent } from '@/types/ToolProgressEvent';
import type { PlatformAuthRecord } from '@/types/PlatformAuthRecord';

import { OnlineAuthPanel } from './online-auth-panel';

function detectPlatform(rawUrl: string): OnlineVideoPlatform | null {
  const trimmed = rawUrl.trim();
  if (trimmed === '') {
    return null;
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed.includes('://') ? trimmed : `https://${trimmed}`);
  } catch {
    return null;
  }
  const host = parsed.hostname.toLowerCase();
  if (host === 'youtu.be' || host === 'youtube.com' || host.endsWith('.youtube.com')) {
    return 'youtube';
  }
  if (host === 'b23.tv' || host === 'bilibili.com' || host.endsWith('.bilibili.com')) {
    return 'bilibili';
  }
  return null;
}

function platformDisplayName(platform: OnlineVideoPlatform): string {
  return platform === 'youtube'
    ? t('onlineImport.platformYoutube')
    : t('onlineImport.platformBilibili');
}

function useOnlineImportProgress(
  importing: boolean,
  onProgress: (event: OnlineImportProgress) => void,
): void {
  useEffect(() => {
    if (!importing) {
      return undefined;
    }
    let active = true;
    let unlisten: (() => void) | undefined;

    void listenOnlineImportProgress((event) => {
      if (active) {
        onProgress(event);
      }
    })
      .then((fn) => {
        if (active) {
          unlisten = fn;
        } else {
          fn();
        }
        return undefined;
      })
      .catch(() => {});

    return () => {
      active = false;
      unlisten?.();
    };
  }, [importing, onProgress]);
}

function CompactAuthBadge({
  platform,
  status,
  onClick,
}: {
  platform: OnlineVideoPlatform;
  status: OnlineAuthStatus;
  onClick: () => void;
}) {
  const name = platformDisplayName(platform);

  if (status === 'signed_in') {
    return (
      <button type="button" onClick={onClick} className="cursor-pointer">
        <Badge
          variant="outline"
          className="border-emerald-500/30 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
        >
          <CheckCircle2Icon aria-hidden="true" />
          {t('onlineAuth.strip.platformSignedIn', { platform: name })}
        </Badge>
      </button>
    );
  }
  if (status === 'expired') {
    return (
      <button type="button" onClick={onClick} className="cursor-pointer">
        <Badge
          variant="outline"
          className="border-amber-500/30 bg-amber-500/15 text-amber-700 dark:text-amber-300"
        >
          <AlertTriangleIcon aria-hidden="true" />
          {t('onlineAuth.strip.platformExpired', { platform: name })}
        </Badge>
      </button>
    );
  }
  if (status === 'error') {
    return (
      <button type="button" onClick={onClick} className="cursor-pointer">
        <Badge variant="destructive">
          <AlertCircleIcon aria-hidden="true" />
          {t('onlineAuth.strip.platformError', { platform: name })}
        </Badge>
      </button>
    );
  }
  return (
    <button type="button" onClick={onClick} className="cursor-pointer">
      <Badge variant="secondary">
        {t('onlineAuth.strip.platformNotConfigured', { platform: name })}
      </Badge>
    </button>
  );
}

function AuthStatusStrip({
  overview,
  authPanelOpen,
  onToggleAuthPanel,
  onOpenPlatform,
}: {
  overview: OnlineAuthOverview | undefined;
  authPanelOpen: boolean;
  onToggleAuthPanel: () => void;
  onOpenPlatform: (platform: OnlineVideoPlatform) => void;
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border bg-muted/30 px-3 py-2">
      <div className="flex flex-wrap items-center gap-1.5">
        <KeyRoundIcon className="size-3.5 text-muted-foreground" aria-hidden="true" />
        {overview !== undefined ? (
          <>
            <CompactAuthBadge
              platform="youtube"
              status={overview.youtube.status}
              onClick={() => onOpenPlatform('youtube')}
            />
            <CompactAuthBadge
              platform="bilibili"
              status={overview.bilibili.status}
              onClick={() => onOpenPlatform('bilibili')}
            />
          </>
        ) : (
          <span className="text-xs text-muted-foreground">{t('onlineAuth.strip.label')}</span>
        )}
      </div>

      <Button type="button" variant="ghost" size="sm" onClick={onToggleAuthPanel}>
        {t('onlineAuth.strip.manageSignIn')}
        {authPanelOpen ? (
          <ChevronUpIcon aria-hidden="true" />
        ) : (
          <ChevronDownIcon aria-hidden="true" />
        )}
      </Button>
    </div>
  );
}

function formatPercentLabel(percent: number): string {
  const clamped = Math.min(100, Math.max(0, percent));
  return clamped >= 100 ? '100%' : `${clamped.toFixed(1)}%`;
}

function formatDownloadMetrics(progress: OnlineImportProgress | null): string {
  if (progress === null) {
    return '';
  }
  const parts: string[] = [];
  const downloaded = progress.downloaded_bytes ?? null;
  const total = progress.total_bytes ?? null;
  if (downloaded !== null && total !== null && total > 0) {
    parts.push(`${prettyBytes(downloaded)} / ${prettyBytes(total)}`);
  } else if (downloaded !== null && downloaded > 0) {
    parts.push(prettyBytes(downloaded));
  }
  if (progress.speed !== undefined && progress.speed !== '') {
    parts.push(progress.speed);
  }
  if (progress.eta !== undefined && progress.eta !== '') {
    parts.push(`ETA ${progress.eta}`);
  }
  return parts.join(' · ');
}

function ImportProgressPanel({ progress }: { progress: OnlineImportProgress | null }) {
  const percent = progress?.percent ?? null;
  const metrics = formatDownloadMetrics(progress);

  return (
    <div className="flex flex-col gap-2 rounded-md border bg-muted/40 p-3">
      <div className="flex items-center justify-between gap-2 text-xs">
        <span className="flex min-w-0 items-center gap-2 font-medium">
          <Spinner className="size-3.5 shrink-0" />
          <span className="truncate">{progress?.message ?? t('onlineImport.starting')}</span>
        </span>
        {percent !== null && (
          <span className="shrink-0 tabular-nums text-muted-foreground">
            {formatPercentLabel(percent)}
          </span>
        )}
      </div>
      <Progress value={percent} className="h-2" />
      {metrics !== '' && (
        <div className="flex items-center justify-end text-[11px] tabular-nums text-muted-foreground">
          {metrics}
        </div>
      )}
    </div>
  );
}

function signInButtonLabel(platform: OnlineVideoPlatform | null): string {
  if (platform === 'youtube') {
    return t('onlineAuth.signInYoutube');
  }
  if (platform === 'bilibili') {
    return t('onlineAuth.signInBilibili');
  }
  return t('onlineAuth.signInGeneric');
}

function ClassifiedErrorCard({
  parsedError,
  importing,
  onRetry,
  onOpenAuth,
}: {
  parsedError: ParsedOnlineImportError;
  importing: boolean;
  onRetry: () => void;
  onOpenAuth: (platform: OnlineVideoPlatform) => void;
}) {
  const targetPlatform = parsedError.platformHint ?? 'youtube';

  return (
    <Alert variant="destructive">
      <AlertCircleIcon className="size-4" aria-hidden="true" />
      <AlertTitle>{t(parsedError.titleKey)}</AlertTitle>
      <AlertDescription className="flex flex-col gap-2.5">
        <span>{t(parsedError.actionableHintKey)}</span>

        <div className="flex flex-wrap items-center gap-2">
          {parsedError.requiresAuth && (
            <Button
              type="button"
              size="sm"
              disabled={importing}
              onClick={() => onOpenAuth(targetPlatform)}
            >
              <KeyRoundIcon aria-hidden="true" />
              {signInButtonLabel(parsedError.platformHint)}
            </Button>
          )}
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={importing}
            onClick={onRetry}
          >
            <RefreshCwIcon aria-hidden="true" />
            {t('onlineImport.retry')}
          </Button>
        </div>

        {parsedError.detail !== '' && (
          <details className="text-[11px] opacity-85">
            <summary className="cursor-pointer select-none font-medium">
              {t('onlineImport.errors.showTechnicalDetails')}
            </summary>
            <p className="mt-1 break-all font-mono">{parsedError.detail}</p>
          </details>
        )}
      </AlertDescription>
    </Alert>
  );
}

function ImportWarningsAlert({ warnings }: { warnings: string[] }) {
  const uniqueWarnings = [...new Set(warnings.filter((item) => item.trim() !== ''))];
  if (uniqueWarnings.length === 0) {
    return null;
  }

  return (
    <Alert className="border-amber-500/30 bg-amber-500/10 py-2 text-amber-800 dark:text-amber-200">
      <AlertTriangleIcon
        className="size-4 text-amber-600 dark:text-amber-400"
        aria-hidden="true"
      />
      <AlertTitle>{t('onlineImport.warningsTitle')}</AlertTitle>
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

function YoutubeJsRuntimeAlert({ status }: { status: JsRuntimeStatus | undefined }) {
  if (status === undefined) {
    return null;
  }
  const trimmedWarning = status.warning?.trim() ?? '';
  if (trimmedWarning === '' && status.available) {
    return null;
  }

  const title = !status.available
    ? t('onlineAuth.jsRuntime.missingTitle')
    : t('onlineAuth.jsRuntime.warningTitle');
  const description =
    trimmedWarning !== '' ? trimmedWarning : t('onlineAuth.jsRuntime.missingDescription');

  return (
    <Alert className="border-amber-500/30 bg-amber-500/10 py-2 text-amber-800 dark:text-amber-200">
      <AlertTriangleIcon className="size-4 text-amber-600 dark:text-amber-400" aria-hidden="true" />
      <AlertTitle>{title}</AlertTitle>
      <AlertDescription className="text-amber-800/90 dark:text-amber-200/90">
        {description}
      </AlertDescription>
    </Alert>
  );
}

function ImportStatusAlerts({
  result,
  parsedError,
  signedInAfterError,
  importing,
  onRetry,
  onOpenAuth,
}: {
  result: OnlineImportResult | null;
  parsedError: ParsedOnlineImportError | null;
  signedInAfterError: OnlineVideoPlatform | null;
  importing: boolean;
  onRetry: () => void;
  onOpenAuth: (platform: OnlineVideoPlatform) => void;
}) {
  if (signedInAfterError !== null && result === null) {
    return (
      <Alert className="border-emerald-500/30 bg-emerald-500/10">
        <CheckCircle2Icon className="size-4 text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
        <AlertTitle>{t('onlineAuth.readyToRetryTitle')}</AlertTitle>
        <AlertDescription className="flex flex-col gap-2">
          <span>
            {t('onlineAuth.readyToRetryDescription', {
              platform: platformDisplayName(signedInAfterError),
            })}
          </span>
          <div>
            <Button type="button" size="sm" disabled={importing} onClick={onRetry}>
              <RefreshCwIcon aria-hidden="true" />
              {t('onlineAuth.retryImportButton')}
            </Button>
          </div>
        </AlertDescription>
      </Alert>
    );
  }

  if (parsedError !== null) {
    return (
      <ClassifiedErrorCard
        parsedError={parsedError}
        importing={importing}
        onRetry={onRetry}
        onOpenAuth={onOpenAuth}
      />
    );
  }

  if (result === null) {
    return null;
  }

  const hasMultiPage = typeof result.page_count === 'number' && result.page_count > 1;

  return (
    <div className="flex flex-col gap-2">
      <Alert>
        <CheckCircle2Icon className="size-4" aria-hidden="true" />
        <AlertTitle>
          {result.already_existed
            ? t('onlineImport.alreadyInLibraryTitle')
            : t('onlineImport.successTitle')}
        </AlertTitle>
        <AlertDescription>
          {result.already_existed
            ? t('onlineImport.alreadyInLibraryDescription', { title: result.song.title })
            : t('onlineImport.successDescription', { title: result.song.title })}
        </AlertDescription>
      </Alert>

      {result.warnings.length > 0 && <ImportWarningsAlert warnings={result.warnings} />}

      {hasMultiPage && (
        <Alert>
          <InfoIcon className="size-4" aria-hidden="true" />
          <AlertTitle>{t('onlineImport.multiPageTitle')}</AlertTitle>
          <AlertDescription>
            {t('onlineImport.multiPageDescription', { count: result.page_count })}
          </AlertDescription>
        </Alert>
      )}
    </div>
  );
}

export function OnlineImportDialog() {
  useTranslation();
  const { mode, close } = useDialog();
  const queryClient = useQueryClient();
  const open = mode === 'online-import';

  const [url, setUrl] = useState('');
  const [autoAnalyze, setAutoAnalyze] = useState(true);
  const [importing, setImporting] = useState(false);
  const [progress, setProgress] = useState<OnlineImportProgress | null>(null);
  const [toolProgress, setToolProgress] = useState<ToolProgressEvent | null>(null);
  const [result, setResult] = useState<OnlineImportResult | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [authPanelOpen, setAuthPanelOpen] = useState(false);
  const [authPlatform, setAuthPlatform] = useState<OnlineVideoPlatform>('youtube');
  const [signedInAfterError, setSignedInAfterError] = useState<OnlineVideoPlatform | null>(null);

  const detectedPlatform = detectPlatform(url);
  useOnlineImportProgress(importing, setProgress);

  useEffect(() => {
    if (!importing) {
      return undefined;
    }
    let active = true;
    let unlisten: (() => void) | undefined;
    void listenToolProgress((ev) => {
      if (!active) {
        return;
      }
      if (isToolProgressActive(ev)) {
        setToolProgress(ev);
      } else {
        setToolProgress(null);
      }
    }).then((fn) => {
      if (active) {
        unlisten = fn;
      } else {
        fn();
      }
      return undefined;
    });
    return () => {
      active = false;
      unlisten?.();
    };
  }, [importing]);

  const authOverviewQuery = useQuery({
    queryKey: ONLINE_AUTH_OVERVIEW,
    queryFn: getOnlineAuthOverview,
    enabled: open,
  });

  const parsedError =
    errorMessage !== null ? parseOnlineImportError(errorMessage, detectedPlatform) : null;

  const runImport = async (): Promise<void> => {
    const trimmed = url.trim();
    if (trimmed === '' || importing) {
      return;
    }

    setImporting(true);
    setErrorMessage(null);
    setResult(null);
    setProgress(null);
    setToolProgress(null);
    setSignedInAfterError(null);
    setAuthPanelOpen(false);

    try {
      const importResult = await importOnlineSong(trimmed, autoAnalyze);
      setResult(importResult);
      void queryClient.invalidateQueries({ queryKey: SONGS });
      void queryClient.invalidateQueries({ queryKey: SONGS_META });
      void queryClient.invalidateQueries({ queryKey: MENU });
      void queryClient.invalidateQueries({ queryKey: ANALYSIS_QUEUE });
    } catch (error) {
      const raw = error instanceof Error ? error.message : String(error);
      setErrorMessage(raw);
      const parsed = parseOnlineImportError(raw, detectPlatform(trimmed));
      if (parsed.requiresAuth || parsed.isExpired) {
        void queryClient.invalidateQueries({ queryKey: ONLINE_AUTH_OVERVIEW });
      }
    } finally {
      setImporting(false);
    }
  };

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    void runImport();
  };

  const handleOpenChange = (nextOpen: boolean) => {
    if (!nextOpen && !importing) {
      setAuthPanelOpen(false);
      close();
    }
  };

  const openAuthForPlatform = (platform: OnlineVideoPlatform) => {
    setAuthPlatform(platform);
    setAuthPanelOpen(true);
  };

  const handleAuthChanged = (platform: OnlineVideoPlatform, record: PlatformAuthRecord) => {
    if (record.status === 'signed_in' && errorMessage !== null && url.trim() !== '') {
      setSignedInAfterError(platform);
      setAuthPanelOpen(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={handleOpenChange}>
      <DialogContent
        className={cn(
          'max-h-[90vh] overflow-y-auto',
          authPanelOpen ? 'sm:max-w-2xl' : 'sm:max-w-lg',
        )}
      >
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <GlobeIcon className="size-4" aria-hidden="true" />
            {t('onlineImport.dialogTitle')}
          </DialogTitle>
          <DialogDescription>{t('onlineImport.dialogDescription')}</DialogDescription>
        </DialogHeader>

        <AuthStatusStrip
          overview={authOverviewQuery.data}
          authPanelOpen={authPanelOpen}
          onToggleAuthPanel={() => {
            if (!authPanelOpen && detectedPlatform !== null) {
              setAuthPlatform(detectedPlatform);
            }
            setAuthPanelOpen((prev) => !prev);
          }}
          onOpenPlatform={openAuthForPlatform}
        />

        {authPanelOpen && (
          <div className="rounded-lg border bg-background/60 p-3">
            <OnlineAuthPanel
              initialPlatform={authPlatform}
              compact
              onAuthChanged={handleAuthChanged}
            />
          </div>
        )}

        <form onSubmit={handleSubmit} className="flex flex-col gap-4">
          <div className="flex flex-col gap-2">
            <div className="flex items-center justify-between gap-2">
              <Label htmlFor="online-import-url">{t('onlineImport.urlLabel')}</Label>
              {detectedPlatform !== null && (
                <Badge variant="secondary">{platformDisplayName(detectedPlatform)}</Badge>
              )}
            </div>
            <Input
              id="online-import-url"
              type="url"
              value={url}
              disabled={importing}
              onChange={(event) => {
                setUrl(event.target.value);
                setErrorMessage(null);
                setSignedInAfterError(null);
              }}
              placeholder={t('onlineImport.urlPlaceholder')}
              autoComplete="off"
            />
            <p className="text-xs text-muted-foreground">{t('onlineImport.supportedHint')}</p>
          </div>

          {detectedPlatform === 'youtube' && (
            <YoutubeJsRuntimeAlert status={authOverviewQuery.data?.capabilities.js_runtime} />
          )}

          <div className="flex items-center gap-2">
            <Checkbox
              id="online-import-auto-analyze"
              checked={autoAnalyze}
              disabled={importing}
              onCheckedChange={(checked) => setAutoAnalyze(checked === true)}
            />
            <Label htmlFor="online-import-auto-analyze" className="cursor-pointer font-normal">
              {t('onlineImport.autoAnalyzeLabel')}
            </Label>
          </div>

          {importing && toolProgress !== null && (
            <BlockingToolProgressCard progress={toolProgress} />
          )}

          {importing && toolProgress === null && <ImportProgressPanel progress={progress} />}

          <ImportStatusAlerts
            result={result}
            parsedError={parsedError}
            signedInAfterError={signedInAfterError}
            importing={importing}
            onRetry={() => {
              void runImport();
            }}
            onOpenAuth={openAuthForPlatform}
          />

          <DialogFooter>
            <Button type="button" variant="outline" disabled={importing} onClick={close}>
              {t('common.actions.close')}
            </Button>
            <Button type="submit" disabled={importing || url.trim() === ''}>
              {importing ? (
                <>
                  <Spinner className="size-4" />
                  {t('onlineImport.importing')}
                </>
              ) : (
                <>
                  <DownloadIcon aria-hidden="true" />
                  {t('onlineImport.importButton')}
                </>
              )}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
