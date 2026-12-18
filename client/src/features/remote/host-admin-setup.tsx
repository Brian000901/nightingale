import { useState, type FormEvent } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { invoke } from '@/bridge/runtime';
import { useTranslation } from '@/i18n';
import { Button } from '@/shared/components/ui/button';
import { Input } from '@/shared/components/ui/input';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/shared/components/ui/dialog';

export function HostAdminSetup() {
  const { t } = useTranslation();
  const client = useQueryClient();
  const { data: configured } = useQuery({
    queryKey: ['host-admin-configured'],
    queryFn: () => invoke<boolean>('host_admin_password_configured'),
    refetchOnWindowFocus: false,
  });
  const [password, setPassword] = useState('');
  const [confirmation, setConfirmation] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(false);
  const valid = password === confirmation && password === password.trim()
    && Array.from(password).length >= 8 && Array.from(password).length <= 256
    && !/[\r\n\0]/.test(password);
  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!valid || busy) return;
    setBusy(true);
    setError(false);
    try {
      await invoke('host_set_initial_admin_password', { password });
      setPassword('');
      setConfirmation('');
      client.setQueryData(['host-admin-configured'], true);
    } catch {
      setError(true);
    } finally {
      setBusy(false);
    }
  };
  return (
    <Dialog open={configured === false}>
      <DialogContent showCloseButton={false} onEscapeKeyDown={(event) => event.preventDefault()} onInteractOutside={(event) => event.preventDefault()}>
        <DialogHeader>
          <DialogTitle>{t('remote.adminSetup.title')}</DialogTitle>
          <DialogDescription>{t('remote.adminSetup.description')}</DialogDescription>
        </DialogHeader>
        <form className="flex flex-col gap-3" onSubmit={(event) => void submit(event)}>
          <label htmlFor="host-admin-password">{t('remote.adminSetup.password')}</label>
          <Input id="host-admin-password" type="password" autoComplete="new-password" required value={password} onChange={(event) => setPassword(event.target.value)} />
          <label htmlFor="host-admin-confirm">{t('remote.adminSetup.confirm')}</label>
          <Input id="host-admin-confirm" type="password" autoComplete="new-password" required value={confirmation} onChange={(event) => setConfirmation(event.target.value)} />
          {confirmation !== '' && !valid && <p className="text-destructive">{t('remote.adminSetup.invalid')}</p>}
          {error && <p role="alert" className="text-destructive">{t('remote.adminSetup.failed')}</p>}
          <Button type="submit" disabled={!valid || busy}>{t('remote.adminSetup.save')}</Button>
        </form>
      </DialogContent>
    </Dialog>
  );
}
