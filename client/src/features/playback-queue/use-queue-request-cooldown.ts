import { useEffect, useRef, useState, useCallback } from 'react';

const COOLDOWN_MS = 10_000;

/** The parent owns the cooldown so clearing the search or changing its source
 * cannot unlock another request prematurely. The ref also guards rapid taps
 * before React has rendered the disabled buttons. */
export function useQueueRequestCooldown(onAccepted: () => void) {
  const pending = useRef(false);
  const deadline = useRef(0);
  const [submitting, setSubmitting] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const coolingDown = seconds > 0;

  useEffect(() => {
    if (!coolingDown) return;
    const timer = setInterval(() => {
      setSeconds(Math.max(0, Math.ceil((deadline.current - Date.now()) / 1000)));
    }, 200);
    return () => clearInterval(timer);
  }, [coolingDown]);

  const begin = useCallback(() => {
    if (pending.current || Date.now() < deadline.current) return false;
    pending.current = true;
    setSubmitting(true);
    return true;
  }, []);

  const finish = useCallback((accepted: boolean) => {
    if (accepted) {
      deadline.current = Date.now() + COOLDOWN_MS;
      setSeconds(COOLDOWN_MS / 1000);
    }
    pending.current = false;
    setSubmitting(false);
    if (accepted) onAccepted();
  }, [onAccepted]);

  return { begin, finish, submitting, seconds, blocked: submitting || seconds > 0 };
}

export type QueueRequestCooldown = ReturnType<typeof useQueueRequestCooldown>;
