import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';

const sourcePath = resolve(
  dirname(fileURLToPath(import.meta.url)),
  '../src/shared/utils/clipboard.ts',
);
const sourceCode = readFileSync(sourcePath, 'utf8');

// Strip simple TypeScript parameter/return annotations so this test can run
// both with and without `node_modules` installed.
const jsCode = sourceCode
  .replace(/\(text: string\): Promise<boolean>/g, '(text)')
  .replace(/\(text: string\): boolean/g, '(text)');

const moduleUrl = `data:text/javascript;base64,${Buffer.from(jsCode, 'utf8').toString('base64')}`;
const { copyTextToClipboard } = await import(moduleUrl);

function withMockGlobals(overrides, fn) {
  const saved = {};
  for (const [key, value] of Object.entries(overrides)) {
    saved[key] = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, {
      configurable: true,
      writable: true,
      value,
    });
  }

  return Promise.resolve()
    .then(fn)
    .finally(() => {
      for (const [key, desc] of Object.entries(saved)) {
        if (desc === undefined) {
          delete globalThis[key];
        } else {
          Object.defineProperty(globalThis, key, desc);
        }
      }
    });
}

function createMockDocument(execResult) {
  const appended = [];
  const removed = [];
  let selectedText = null;
  let execCommandCalls = [];

  const mockDocument = {
    body: {
      appendChild(el) {
        appended.push(el);
      },
    },
    createElement(tag) {
      assert.equal(tag, 'textarea');
      const el = {
        value: '',
        style: {},
        attributes: {},
        setAttribute(k, v) {
          this.attributes[k] = v;
        },
        focus() {},
        select() {
          selectedText = this.value;
        },
        setSelectionRange() {},
        remove() {
          removed.push(this);
        },
      };
      return el;
    },
    execCommand(cmd) {
      execCommandCalls.push(cmd);
      return execResult;
    },
  };

  return {
    mockDocument,
    getState: () => ({ appended, removed, selectedText, execCommandCalls }),
  };
}

describe('copyTextToClipboard plain-HTTP fallback', () => {
  it('uses navigator.clipboard.writeText when available in secure contexts', async () => {
    const writes = [];
    const { mockDocument, getState } = createMockDocument(true);

    await withMockGlobals(
      {
        navigator: {
          clipboard: {
            async writeText(value) {
              writes.push(value);
            },
          },
        },
        document: mockDocument,
      },
      async () => {
        const ok = await copyTextToClipboard('http://192.168.1.50:8080/bg-upload?token=abc');
        assert.equal(ok, true);
        assert.deepEqual(writes, ['http://192.168.1.50:8080/bg-upload?token=abc']);
        assert.equal(getState().execCommandCalls.length, 0);
      },
    );
  });

  it('falls back to execCommand("copy") when navigator.clipboard is unavailable (plain HTTP LAN)', async () => {
    const { mockDocument, getState } = createMockDocument(true);

    await withMockGlobals(
      {
        navigator: {},
        document: mockDocument,
      },
      async () => {
        const url = 'http://192.168.1.50:64449/q?t=deadbeef';
        const ok = await copyTextToClipboard(url);
        assert.equal(ok, true);
        const state = getState();
        assert.equal(state.selectedText, url);
        assert.deepEqual(state.execCommandCalls, ['copy']);
        assert.equal(state.appended.length, 1);
        assert.equal(state.removed.length, 1);
      },
    );
  });

  it('falls back to execCommand("copy") when navigator.clipboard.writeText rejects', async () => {
    const { mockDocument, getState } = createMockDocument(true);

    await withMockGlobals(
      {
        navigator: {
          clipboard: {
            async writeText() {
              throw new Error('NotAllowedError');
            },
          },
        },
        document: mockDocument,
      },
      async () => {
        const ok = await copyTextToClipboard('http://10.0.0.12:8080/q?t=1234');
        assert.equal(ok, true);
        assert.deepEqual(getState().execCommandCalls, ['copy']);
      },
    );
  });
});
