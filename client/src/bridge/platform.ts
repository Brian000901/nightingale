import { isTauri } from './runtime';

// Fork builds are distributed manually through GitHub Actions. Never let a
// test installation replace itself with the upstream signed release.
export type UpdateChannel = 'auto' | 'manual-tauri' | 'self-hosted-web';

const updateChannel = (): UpdateChannel => isTauri ? 'manual-tauri' : 'self-hosted-web';

export const UPDATE_CHANNEL = updateChannel();
export const UPDATES_SUPPORTED: boolean = UPDATE_CHANNEL === 'auto';
