import { ExternalLinkIcon, InfoIcon, ServerIcon } from 'lucide-react';

import type { UnsupportedChannel } from '@/features/updates/queries/use-update';
import { t } from '@/i18n';

import { CURRENT_VERSION, InfoLine, PairFooter, type FocusCtx, type ViewParts } from '../parts';

type Args = {
  ctx: FocusCtx;
  channel: UnsupportedChannel;
  onClose: () => void;
  onOpenReleases: () => void;
  onOpenSelfHostedDocs: () => void;
};

/**
 * Two distinct "manual update" stories share the same dialog layout:
 *
 *  - Fork desktop build: no signed updater, user downloads
 *    the next release tarball from GitHub.
 *  - Self-hosted web build: nightingale runs as a service on a host the
 *    user controls; updating means SSHing in and re-running the install
 *    script (which already preserves data / config / library).
 *
 * The desktop-Linux copy is byte-identical to the previous version of this
 * view so behaviour for that build doesn't regress.
 */
export const unsupportedView = ({
  ctx,
  channel,
  onClose,
  onOpenReleases,
  onOpenSelfHostedDocs,
}: Args): ViewParts => {
  if (channel === 'self-hosted-web') {
    return selfHostedWebView({ ctx, onClose, onOpenSelfHostedDocs });
  }
  return linuxTauriView({ ctx, onClose, onOpenReleases });
};

type LinuxArgs = {
  ctx: FocusCtx;
  onClose: () => void;
  onOpenReleases: () => void;
};

const linuxTauriView = ({ ctx, onClose, onOpenReleases }: LinuxArgs): ViewParts => ({
  description: 'updates.unsupported.linuxBuildsUseManualUpdatesDescription',
  body: (
    <InfoLine icon={InfoIcon}>
      {t('updates.unsupported.autoUpdateIsnTSupportedDescription', { value1: CURRENT_VERSION })}
    </InfoLine>
  ),
  footer: (
    <PairFooter
      ctx={ctx}
      onClose={onClose}
      primaryLabel="updates.actions.openReleases"
      primaryIcon={ExternalLinkIcon}
      onPrimary={onOpenReleases}
    />
  ),
});

type SelfHostedArgs = {
  ctx: FocusCtx;
  onClose: () => void;
  onOpenSelfHostedDocs: () => void;
};

const selfHostedWebView = ({ ctx, onClose, onOpenSelfHostedDocs }: SelfHostedArgs): ViewParts => ({
  description: 'updates.unsupported.selfHostedInstanceUpdateByDescription',
  body: (
    <div className="flex flex-col gap-3">
      <InfoLine icon={ServerIcon}>
        {t('updates.unsupported.youReUsingASelfDescription', { value1: CURRENT_VERSION })}
      </InfoLine>
      <p className="text-sm text-muted-foreground">GitHub → Actions → Fork build → Linux Web Server</p>
    </div>
  ),
  footer: (
    <PairFooter
      ctx={ctx}
      onClose={onClose}
      primaryLabel="updates.actions.openSelfHostedDocs"
      primaryIcon={ExternalLinkIcon}
      onPrimary={onOpenSelfHostedDocs}
    />
  ),
});
