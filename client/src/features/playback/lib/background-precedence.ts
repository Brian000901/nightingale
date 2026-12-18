export type PrecedenceTheme =
  | { readonly kind: 'shader'; readonly id: string; readonly name: string }
  | { readonly kind: 'pixabay' }
  | { readonly kind: 'source' }
  | {
      readonly kind: 'custom';
      readonly background: {
        readonly id: string;
        readonly name: string;
        readonly background_type: 'image' | 'shader' | 'video';
      };
    };

export type PrecedenceSelection =
  | { readonly kind: 'built_in_shader'; readonly id: string }
  | { readonly kind: 'pixabay' }
  | { readonly kind: 'custom'; readonly id: string };

export type PrecedenceConfig = {
  readonly last_background?: PrecedenceSelection | null;
  readonly last_theme?: number | null;
};

export type PrecedenceSong = {
  readonly is_video: boolean;
  readonly custom_background_id?: string | null;
};

export type BackgroundSourceKind =
  | 'original_video'
  | 'custom_image'
  | 'custom_video'
  | 'custom_shader'
  | 'pixabay'
  | 'built_in_shader';

export type BackgroundSourceDescription = {
  readonly kind: BackgroundSourceKind;
  readonly label?: string;
  readonly isOverridingOriginalVideo: boolean;
};

const PITCH_GUIDE_SHADER_ID = 'pitch-guide';

function unreachable(value: never): never {
  throw new Error(`Unknown background variant: ${JSON.stringify(value)}`);
}

export function precedenceThemeKey(theme: PrecedenceTheme): string {
  switch (theme.kind) {
    case 'shader':
      return `shader:${theme.id}`;
    case 'pixabay':
      return 'pixabay';
    case 'source':
      return 'source';
    case 'custom':
      return `custom:${theme.background.id}`;
    default:
      return unreachable(theme);
  }
}

export function precedenceSelectionKey(selection: PrecedenceSelection): string {
  switch (selection.kind) {
    case 'built_in_shader':
      return `shader:${selection.id}`;
    case 'pixabay':
      return 'pixabay';
    case 'custom':
      return `custom:${selection.id}`;
    default:
      return unreachable(selection);
  }
}

function hasThemeKey(themes: readonly PrecedenceTheme[], key: string): boolean {
  return themes.some((theme) => precedenceThemeKey(theme) === key);
}

function resolveSongCustomKey(
  themes: readonly PrecedenceTheme[],
  song: PrecedenceSong,
): string | null {
  const customId = song.custom_background_id;
  if (typeof customId !== 'string' || customId === '') {
    return null;
  }
  const customKey = `custom:${customId}`;
  return hasThemeKey(themes, customKey) ? customKey : null;
}

function resolveConfigSelectionKey(
  themes: readonly PrecedenceTheme[],
  config: PrecedenceConfig | null | undefined,
): string | null {
  const selection = config?.last_background;
  if (selection === null || selection === undefined) {
    return null;
  }
  const selected = precedenceSelectionKey(selection);
  return hasThemeKey(themes, selected) ? selected : null;
}

function resolveLegacyThemeKey(
  themes: readonly PrecedenceTheme[],
  rawLegacyIndex: number | null | undefined,
): string | null {
  if (typeof rawLegacyIndex !== 'number') {
    return null;
  }
  const pitchGuideIndex = themes.findIndex(
    (theme) => theme.kind === 'shader' && theme.id === PITCH_GUIDE_SHADER_ID,
  );
  const adjustedIndex =
    pitchGuideIndex >= 0 && rawLegacyIndex >= pitchGuideIndex ? rawLegacyIndex + 1 : rawLegacyIndex;
  if (adjustedIndex < 0 || adjustedIndex >= themes.length) {
    return null;
  }
  const legacy = themes[adjustedIndex];
  return legacy.kind === 'source' ? null : precedenceThemeKey(legacy);
}

export function resolveInitialBackgroundKey(input: {
  readonly themes: readonly PrecedenceTheme[];
  readonly config?: PrecedenceConfig | null;
  readonly song: PrecedenceSong;
}): string {
  const { themes, config, song } = input;

  const customKey = resolveSongCustomKey(themes, song);
  if (customKey !== null) {
    return customKey;
  }

  if (song.is_video && hasThemeKey(themes, 'source')) {
    return 'source';
  }

  return (
    resolveConfigSelectionKey(themes, config) ??
    resolveLegacyThemeKey(themes, config?.last_theme) ??
    precedenceThemeKey(themes[0])
  );
}

export function resolveErrorFallbackKind(input: {
  readonly failedThemeKind: PrecedenceTheme['kind'];
  readonly hasSourceVideo: boolean;
}): 'source' | 'shader' {
  if (input.failedThemeKind === 'custom' && input.hasSourceVideo) {
    return 'source';
  }
  return 'shader';
}

function customBackgroundKind(
  backgroundType: 'image' | 'shader' | 'video',
): 'custom_image' | 'custom_video' | 'custom_shader' {
  switch (backgroundType) {
    case 'image':
      return 'custom_image';
    case 'video':
      return 'custom_video';
    case 'shader':
      return 'custom_shader';
    default:
      return unreachable(backgroundType);
  }
}

export function describeBackgroundSource(
  theme: PrecedenceTheme,
  song: Pick<PrecedenceSong, 'is_video'>,
): BackgroundSourceDescription {
  switch (theme.kind) {
    case 'source':
      return { kind: 'original_video', isOverridingOriginalVideo: false };
    case 'custom':
      return {
        kind: customBackgroundKind(theme.background.background_type),
        label: theme.background.name,
        isOverridingOriginalVideo: song.is_video,
      };
    case 'pixabay':
      return { kind: 'pixabay', isOverridingOriginalVideo: song.is_video };
    case 'shader':
      return {
        kind: 'built_in_shader',
        label: theme.name,
        isOverridingOriginalVideo: song.is_video,
      };
    default:
      return unreachable(theme);
  }
}
