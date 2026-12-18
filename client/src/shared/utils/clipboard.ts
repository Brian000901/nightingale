/**
 * Copies text to the clipboard with a plain-HTTP fallback.
 *
 * `navigator.clipboard.writeText` is only available in secure contexts (HTTPS
 * or localhost). When Nightingale is accessed over plain HTTP on a LAN IP
 * (e.g. `http://192.168.1.50:8080`), fall back to a temporary off-screen
 * `<textarea>` + `document.execCommand('copy')` so link copying still works.
 */
export async function copyTextToClipboard(text: string): Promise<boolean> {
  if (
    typeof navigator !== 'undefined' &&
    navigator.clipboard !== undefined &&
    typeof navigator.clipboard.writeText === 'function'
  ) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall through to legacy execCommand fallback on insecure origins or permission denial.
    }
  }

  return copyTextWithExecCommand(text);
}

export function copyTextWithExecCommand(text: string): boolean {
  if (typeof document === 'undefined' || document.body === null) {
    return false;
  }

  const textarea = document.createElement('textarea');
  textarea.value = text;
  textarea.setAttribute('readonly', '');
  textarea.style.position = 'fixed';
  textarea.style.top = '-9999px';
  textarea.style.left = '-9999px';
  textarea.style.opacity = '0';

  document.body.appendChild(textarea);

  let copied = false;
  try {
    textarea.focus();
    textarea.select();
    if (typeof textarea.setSelectionRange === 'function') {
      textarea.setSelectionRange(0, text.length);
    }
    copied = typeof document.execCommand === 'function' && document.execCommand('copy');
  } catch {
    copied = false;
  } finally {
    textarea.remove();
  }

  return copied;
}
