import { useQueryClient } from '@tanstack/react-query';
import { CheckCircle2Icon, CheckIcon, CopyIcon, RefreshCwIcon, SmartphoneIcon } from 'lucide-react';
import { useEffect, useState } from 'react';
import { toast } from 'sonner';

import {
  createBackgroundUploadSession,
  listenSongBackgroundUpdated,
  revokeBackgroundUploadSession,
  type BackgroundUploadSession,
} from '@/bridge/online-import';
import { t, useTranslation } from '@/i18n';
import { Alert, AlertDescription, AlertTitle } from '@/shared/components/ui/alert';
import { Button } from '@/shared/components/ui/button';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/shared/components/ui/dialog';
import { Spinner } from '@/shared/components/ui/spinner';
import { CONFIG, SONGS } from '@/shared/query-keys';
import { copyTextToClipboard } from '@/shared/utils/clipboard';

const COPY_FEEDBACK_MS = 1500;

const qrDataUrl = (svg: string): string => `data:image/svg+xml;utf8,${encodeURIComponent(svg)}`;

function formatCountdown(remainingSecs: number): string {
  const clamped = Math.max(0, Math.floor(remainingSecs));
  const mins = Math.floor(clamped / 60);
  const secs = clamped % 60;
  return `${mins}:${String(secs).padStart(2, '0')}`;
}

function CopyUploadUrlButton({ url }: { url: string }) {
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!copied) {
      return undefined;
    }
    const id = window.setTimeout(() => setCopied(false), COPY_FEEDBACK_MS);
    return () => window.clearTimeout(id);
  }, [copied]);

  const copy = async (): Promise<void> => {
    const ok = await copyTextToClipboard(url);
    if (ok) {
      setCopied(true);
    } else {
      toast.error(t('remote.control.copyFailed'));
    }
  };

  const label = copied ? t('remote.control.copied') : t('remote.control.copyLink');

  return (
    <Button
      type="button"
      variant="outline"
      size="icon-xs"
      aria-label={label}
      title={label}
      onClick={() => void copy()}
    >
      {copied ? <CheckIcon aria-hidden="true" /> : <CopyIcon aria-hidden="true" />}
    </Button>
  );
}

function useSessionCountdown(expiresAtUnix: number | null): number {
  const [nowSec, setNowSec] = useState(() => Math.floor(Date.now() / 1000));

  useEffect(() => {
    if (expiresAtUnix === null) {
      return undefined;
    }
    const interval = window.setInterval(() => {
      setNowSec(Math.floor(Date.now() / 1000));
    }, 1000);
    return () => window.clearInterval(interval);
  }, [expiresAtUnix]);

  if (expiresAtUnix === null) {
    return 0;
  }
  return Math.max(0, expiresAtUnix - nowSec);
}

type SessionState =
  | { readonly status: 'loading' }
  | { readonly status: 'error'; readonly message: string }
  | { readonly status: 'ready'; readonly session: BackgroundUploadSession };

function UploadSessionBody({
  state,
  remainingSecs,
  uploaded,
}: {
  state: SessionState;
  remainingSecs: number;
  uploaded: boolean;
}) {
  if (state.status === 'loading') {
    return (
      <div className="flex flex-col items-center justify-center gap-3 py-8">
        <Spinner className="size-6" />
        <p className="text-sm text-muted-foreground">{t('remoteBg.creatingSession')}</p>
      </div>
    );
  }

  if (state.status === 'error') {
    return (
      <Alert variant="destructive">
        <AlertTitle>{t('remoteBg.sessionErrorTitle')}</AlertTitle>
        <AlertDescription>
          {t('remoteBg.sessionErrorDescription', { error: state.message })}
        </AlertDescription>
      </Alert>
    );
  }

  const { session } = state;
  const expired = remainingSecs <= 0;

  return (
    <div className="flex flex-col items-center gap-3">
      {uploaded && (
        <Alert>
          <CheckCircle2Icon className="size-4" aria-hidden="true" />
          <AlertTitle>{t('remoteBg.uploadReceivedTitle')}</AlertTitle>
          <AlertDescription>{t('remoteBg.uploadReceivedDescription')}</AlertDescription>
        </Alert>
      )}

      {session.qr_svg !== null && session.qr_svg !== '' && (
        <div className="flex size-52 shrink-0 items-center justify-center rounded-xl bg-white p-3 shadow-sm ring-1 ring-black/10">
          <img src={qrDataUrl(session.qr_svg)} alt={t('remoteBg.qrAlt')} className="size-full" />
        </div>
      )}

      <div className="flex w-full items-center gap-1.5">
        <p className="min-w-0 flex-1 break-all text-center font-mono text-xs text-muted-foreground">
          {session.upload_url}
        </p>
        <CopyUploadUrlButton url={session.upload_url} />
      </div>

      <p className="text-xs text-muted-foreground tabular-nums">
        {expired
          ? t('remoteBg.sessionExpired')
          : t('remoteBg.expiresIn', { time: formatCountdown(remainingSecs) })}
      </p>
    </div>
  );
}

function RemoteBgUploadDialogContent({
  fileHash,
  songTitle,
  onClose,
}: {
  fileHash: string | null;
  songTitle: string | null;
  onClose: () => void;
}) {
  const queryClient = useQueryClient();
  const [sessionState, setSessionState] = useState<SessionState>({ status: 'loading' });
  const [uploaded, setUploaded] = useState(false);

  const expiresAtUnix =
    sessionState.status === 'ready' ? sessionState.session.expires_at_unix : null;
  const remainingSecs = useSessionCountdown(expiresAtUnix);

  useEffect(() => {
    let active = true;

    void createBackgroundUploadSession({ fileHash, songTitle })
      .then((session) => {
        if (active) {
          setSessionState({ status: 'ready', session });
        }
        return undefined;
      })
      .catch((err: unknown) => {
        if (active) {
          setSessionState({
            status: 'error',
            message: err instanceof Error ? err.message : String(err),
          });
        }
      });

    return () => {
      active = false;
    };
  }, [fileHash, songTitle]);

  useEffect(() => {
    let active = true;
    let unlisten: (() => void) | undefined;

    void listenSongBackgroundUpdated((payload) => {
      if (!active) {
        return;
      }
      if (fileHash !== null && fileHash !== '' && payload.file_hash !== fileHash) {
        return;
      }
      setUploaded(true);
      void queryClient.invalidateQueries({ queryKey: CONFIG });
      void queryClient.invalidateQueries({ queryKey: SONGS });
      toast.success(t('remoteBg.uploadReceivedTitle'));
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
  }, [fileHash, queryClient]);

  const handleRevokeAndRegenerate = async (): Promise<void> => {
    const currentSessionId =
      sessionState.status === 'ready' ? sessionState.session.session_id : null;
    setSessionState({ status: 'loading' });
    setUploaded(false);

    if (currentSessionId !== null) {
      try {
        await revokeBackgroundUploadSession(currentSessionId);
      } catch {
        // Ignore errors when revoking an already expired or consumed session.
      }
    }

    try {
      const next = await createBackgroundUploadSession({ fileHash, songTitle });
      setSessionState({ status: 'ready', session: next });
    } catch (err) {
      setSessionState({
        status: 'error',
        message: err instanceof Error ? err.message : String(err),
      });
    }
  };

  const hasSongScope = songTitle !== null && songTitle !== '';

  return (
    <DialogContent className="sm:max-w-md">
      <DialogHeader>
        <DialogTitle className="flex items-center gap-2">
          <SmartphoneIcon className="size-4" aria-hidden="true" />
          {t('remoteBg.dialogTitle')}
        </DialogTitle>
        <DialogDescription>
          {hasSongScope
            ? t('remoteBg.dialogDescriptionForSong', { title: songTitle })
            : t('remoteBg.dialogDescription')}
        </DialogDescription>
      </DialogHeader>

      <UploadSessionBody state={sessionState} remainingSecs={remainingSecs} uploaded={uploaded} />

      <DialogFooter className="gap-2 sm:justify-between">
        <Button
          type="button"
          variant="outline"
          disabled={sessionState.status === 'loading'}
          onClick={() => void handleRevokeAndRegenerate()}
        >
          <RefreshCwIcon aria-hidden="true" />
          {t('remoteBg.revokeAndRegenerate')}
        </Button>
        <Button type="button" variant="secondary" onClick={onClose}>
          {t('common.actions.close')}
        </Button>
      </DialogFooter>
    </DialogContent>
  );
}

export type RemoteBgUploadDialogProps = {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  fileHash?: string | null;
  songTitle?: string | null;
};

export function RemoteBgUploadDialog({
  open,
  onOpenChange,
  fileHash = null,
  songTitle = null,
}: RemoteBgUploadDialogProps) {
  useTranslation();

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      {open && (
        <RemoteBgUploadDialogContent
          fileHash={fileHash}
          songTitle={songTitle}
          onClose={() => onOpenChange(false)}
        />
      )}
    </Dialog>
  );
}
