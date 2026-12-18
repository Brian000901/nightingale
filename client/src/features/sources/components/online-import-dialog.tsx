import { useQueryClient } from '@tanstack/react-query';
import {
  AlertCircleIcon,
  CheckCircle2Icon,
  DownloadIcon,
  GlobeIcon,
  InfoIcon,
  RefreshCwIcon,
} from 'lucide-react';
import { useEffect, useState, type FormEvent } from 'react';

import { importOnlineSong, listenOnlineImportProgress } from '@/bridge/online-import';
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
import { ANALYSIS_QUEUE, MENU, SONGS, SONGS_META } from '@/shared/query-keys';
import type { OnlineImportProgress } from '@/types/OnlineImportProgress';
import type { OnlineImportResult } from '@/types/OnlineImportResult';
import type { OnlineVideoPlatform } from '@/types/OnlineVideoPlatform';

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

function ImportProgressPanel({ progress }: { progress: OnlineImportProgress | null }) {
  const percent = progress?.percent ?? null;

  return (
    <div className="flex flex-col gap-2 rounded-md border bg-muted/40 p-3">
      <div className="flex items-center justify-between gap-2 text-xs">
        <span className="flex items-center gap-2 font-medium">
          <Spinner className="size-3.5" />
          {progress?.message ?? t('onlineImport.starting')}
        </span>
        {percent !== null && (
          <span className="tabular-nums text-muted-foreground">{Math.round(percent)}%</span>
        )}
      </div>
      <Progress value={percent ?? 15} />
    </div>
  );
}

function ImportStatusAlerts({
  result,
  errorMessage,
  importing,
  onRetry,
}: {
  result: OnlineImportResult | null;
  errorMessage: string | null;
  importing: boolean;
  onRetry: () => void;
}) {
  if (errorMessage !== null) {
    return (
      <Alert variant="destructive">
        <AlertCircleIcon className="size-4" aria-hidden="true" />
        <AlertTitle>{t('onlineImport.errorTitle')}</AlertTitle>
        <AlertDescription className="flex flex-col gap-2">
          <span>{t('onlineImport.errorDescription', { error: errorMessage })}</span>
          <div>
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
        </AlertDescription>
      </Alert>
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
  const [result, setResult] = useState<OnlineImportResult | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const detectedPlatform = detectPlatform(url);
  useOnlineImportProgress(importing, setProgress);

  const runImport = async (): Promise<void> => {
    const trimmed = url.trim();
    if (trimmed === '' || importing) {
      return;
    }

    setImporting(true);
    setErrorMessage(null);
    setResult(null);
    setProgress(null);

    try {
      const importResult = await importOnlineSong(trimmed, autoAnalyze);
      setResult(importResult);
      void queryClient.invalidateQueries({ queryKey: SONGS });
      void queryClient.invalidateQueries({ queryKey: SONGS_META });
      void queryClient.invalidateQueries({ queryKey: MENU });
      void queryClient.invalidateQueries({ queryKey: ANALYSIS_QUEUE });
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : String(error));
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
      close();
    }
  };

  return (
    <Dialog open={open} onOpenChange={handleOpenChange}>
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <GlobeIcon className="size-4" aria-hidden="true" />
            {t('onlineImport.dialogTitle')}
          </DialogTitle>
          <DialogDescription>{t('onlineImport.dialogDescription')}</DialogDescription>
        </DialogHeader>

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
              }}
              placeholder={t('onlineImport.urlPlaceholder')}
              autoComplete="off"
            />
            <p className="text-xs text-muted-foreground">{t('onlineImport.supportedHint')}</p>
          </div>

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

          {importing && <ImportProgressPanel progress={progress} />}

          <ImportStatusAlerts
            result={result}
            errorMessage={errorMessage}
            importing={importing}
            onRetry={() => void runImport()}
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
