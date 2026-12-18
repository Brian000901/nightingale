import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { CheckIcon, ImageIcon, Trash2Icon, UploadIcon } from 'lucide-react';
import { useRef, useState } from 'react';
import { toast } from 'sonner';
import { z } from 'zod';

import { invoke } from '@/bridge/runtime';
import { BackgroundFitSelect } from '@/features/playback/components/background-fit-select';
import { BUILT_IN_BACKGROUND_OPTIONS, selectionKey } from '@/features/playback/components/theme';
import { t, translateText } from '@/i18n';
import { Button } from '@/shared/components/ui/button';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/shared/components/ui/dialog';
import type { BackgroundSelection } from '@/types/BackgroundSelection';

const selectionSchema = z.discriminatedUnion('kind', [
  z.object({ kind: z.literal('built_in_shader'), id: z.string() }),
  z.object({ kind: z.literal('pixabay') }),
  z.object({ kind: z.literal('custom'), id: z.string() }),
]);
const librarySchema = z.object({
  backgrounds: z.array(z.object({
    id: z.string(),
    name: z.string(),
    kind: z.enum(['image', 'video', 'shader']),
  })),
  selected: selectionSchema.nullable(),
  temporary: z.object({ id: z.string(), name: z.string(), kind: z.enum(['image', 'video']) }).nullable(),
});
const BACKGROUNDS = ['remote-backgrounds'];
const ACCEPT = '.jpg,.jpeg,.png,.webp,.mp4,.webm';

async function upload(file: File) {
  const name = Array.from(file.name.replace(/\.[^.]+$/, '').trim()).slice(0, 80).join('');
  const form = new FormData();
  form.append('name', name || 'Background');
  form.append('file', file);
  const response = await fetch('/api/remote-backgrounds/upload', { method: 'POST', body: form });
  if (!response.ok) {
    throw new Error(await response.text() || `HTTP ${response.status}`);
  }
  return librarySchema.parse(await response.json());
}

export function RemoteBackgrounds() {
  const [open, setOpen] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const queryClient = useQueryClient();
  const { data, isError, isFetching, refetch } = useQuery({
    queryKey: BACKGROUNDS,
    queryFn: async () => librarySchema.parse(await invoke('load_remote_backgrounds')),
    enabled: open,
    refetchInterval: open ? 5000 : false,
    retry: false,
  });
  const mutation = useMutation({
    mutationFn: async (input: File | BackgroundSelection | 'clear' | 'save' | { remove: string }) =>
      input instanceof File
        ? upload(input)
        : librarySchema.parse(await (typeof input === 'string'
          ? invoke(input === 'clear' ? 'clear_temporary_background' : 'save_temporary_background')
          : 'remove' in input ? invoke('remove_remote_background', { id: input.remove }) : invoke('select_remote_background', input))),
    onSuccess: (library) => {
      queryClient.setQueryData(BACKGROUNDS, library);
      toast.success(t('remote.background.applied'));
      void queryClient.invalidateQueries({ queryKey: BACKGROUNDS });
    },
    onError: (error: Error) => toast.error(error.message),
  });
  const selected = !data?.temporary && data?.selected ? selectionKey(data.selected) : '';
  const choices = [
    ...BUILT_IN_BACKGROUND_OPTIONS,
    ...((data?.backgrounds ?? []).map((background) => ({
      selection: { kind: 'custom' as const, id: background.id },
      label: background.name,
    }))),
  ];

  return (
    <>
      <Button variant="outline" className="h-11" onClick={() => setOpen(true)}>
        <ImageIcon aria-hidden="true" />
        {t('remote.background.title')}
      </Button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent className="max-h-[85dvh] overflow-y-auto sm:max-w-lg">
          <DialogHeader>
            <DialogTitle>{t('remote.background.title')}</DialogTitle>
            <DialogDescription>{t('remote.background.description')}</DialogDescription>
          </DialogHeader>
          <BackgroundFitSelect />
          <input
            ref={fileRef}
            type="file"
            accept={ACCEPT}
            className="hidden"
            onChange={(event) => {
              const file = event.currentTarget.files?.[0];
              event.currentTarget.value = '';
              if (file !== undefined) {
                mutation.mutate(file);
              }
            }}
          />
          <Button
            className="h-12 w-full"
            disabled={mutation.isLoading || data === undefined}
            onClick={() => fileRef.current?.click()}
          >
            <UploadIcon aria-hidden="true" />
            {t(mutation.isLoading ? 'settings.backgrounds.adding' : 'remote.background.upload')}
          </Button>
          {isError ? (
            <Button variant="outline" onClick={() => void refetch()}>
              {t('remote.background.retry')}
            </Button>
          ) : null}
          {isFetching && data === undefined ? <p>{t('common.loading')}</p> : null}
          {data?.temporary && (
            <div className="grid gap-2 rounded-md border p-3">
              <p className="font-medium">{t('remote.background.temporary')}</p>
              <p className="break-all text-muted-foreground">{data.temporary.name}</p>
              <div className="grid grid-cols-2 gap-2">
                <Button variant="outline" disabled={mutation.isLoading} onClick={() => mutation.mutate('save')}>{t('remote.background.saveTemporary')}</Button>
                <Button variant="outline" disabled={mutation.isLoading} onClick={() => mutation.mutate('clear')}>{t('remote.background.clearTemporary')}</Button>
              </div>
            </div>
          )}
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
            {choices.map((choice) => {
              const key = selectionKey(choice.selection);
              return (
                <div key={key} className="flex min-w-0 gap-1">
                <Button
                  variant={key === selected ? 'default' : 'outline'}
                  className="h-14 min-w-0 flex-1 justify-start"
                  aria-pressed={key === selected}
                  disabled={mutation.isLoading || data === undefined}
                  onClick={() => mutation.mutate(choice.selection)}
                >
                  {key === selected ? <CheckIcon /> : <ImageIcon />}
                  <span className="truncate">{translateText(choice.label)}</span>
                </Button>
                {choice.selection.kind === 'custom' && <Button variant="ghost" size="icon" className="h-14 shrink-0 text-destructive" disabled={mutation.isLoading} aria-label={t('common.actions.delete')} onClick={() => {
                  if (choice.selection.kind === 'custom' && window.confirm(t('remote.manage.confirm', { title: translateText(choice.label) }))) mutation.mutate({ remove: choice.selection.id });
                }}><Trash2Icon /></Button>}
                </div>
              );
            })}
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}

