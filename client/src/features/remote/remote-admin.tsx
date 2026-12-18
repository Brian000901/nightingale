import { useState, type FormEvent } from 'react';
import { RemoteManagement } from '@/features/remote/remote-management';
import { RemoteQr } from '@/features/remote/remote-control-dialog';
import { RoomQueue, useRoomSession } from '@/features/remote/remote-queue';
import { useTranslation } from '@/i18n';
import { Button } from '@/shared/components/ui/button';
import { Input } from '@/shared/components/ui/input';

export function RemoteAdminPage() {
  const { t } = useTranslation();
  const { data, isLoading } = useRoomSession(false);
  const [password, setPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [showQr, setShowQr] = useState(false);
  const login = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setBusy(true);
    setError('');
    try {
      const response = await fetch('/api/admin/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ password }),
      });
      if (!response.ok) throw new Error(response.status === 429 ? t('remote.room.tooManyAttempts') : response.status === 503 ? t('remote.room.notConfigured') : t('remote.room.incorrectPassword'));
      window.location.reload();
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : t('remote.room.loginFailed'));
      setBusy(false);
    }
  };
  const logout = async () => {
    setBusy(true);
    try {
      const response = await fetch('/api/admin/logout', { method: 'POST' });
      if (!response.ok) throw new Error(t('remote.room.logoutFailed'));
      window.location.reload();
    } catch {
      setError(t('remote.room.logoutFailed'));
      setBusy(false);
    }
  };

  if (isLoading) return <p className="p-6 text-center">{t('common.loading')}</p>;
  if (data?.role === 'admin') {
    return <RoomQueue admin adminHeader={
      <div className="flex flex-col gap-2">
        <div className="flex flex-wrap gap-2">
          <Button variant="outline" className="flex-1" onClick={() => setShowQr(!showQr)}>{t('remote.room.guestQr')}</Button>
          <RemoteManagement />
          <Button variant="outline" disabled={busy} onClick={() => void logout()}>{t('remote.room.signOut')}</Button>
        </div>
        {data.fullHost && <a className="text-sm text-primary underline" href="/">{t('remote.room.hostLibrary')}</a>}
        {showQr && <div className="mx-auto w-full max-w-md"><RemoteQr /></div>}
        {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
      </div>
    } />;
  }
  return (
    <main className="mx-auto flex min-h-dvh max-w-sm flex-col justify-center gap-4 p-6">
      <h1 className="text-2xl font-semibold">{t('remote.room.heading')}</h1>
      <form className="flex flex-col gap-3" onSubmit={(event) => void login(event)}>
        <label htmlFor="admin-password" className="text-sm">{t('remote.room.password')}</label>
        <Input id="admin-password" type="password" autoComplete="current-password" required value={password} onChange={(event) => setPassword(event.target.value)} />
        {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
        <Button type="submit" disabled={busy || !password}>{t('remote.room.signIn')}</Button>
      </form>
    </main>
  );
}

