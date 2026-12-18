import { Progress as ProgressPrimitive } from 'radix-ui';
import * as React from 'react';

import { cn } from '@/shared/utils/cn';

function Progress({
  className,
  value,
  max = 100,
  ...props
}: React.ComponentProps<typeof ProgressPrimitive.Root>) {
  const validValue = value != null && Number.isFinite(value) ? value : null;
  const indeterminate = validValue === null;
  const clamped = validValue === null ? null : Math.min(max, Math.max(0, validValue));
  const percentage = clamped !== null && max > 0 ? (clamped / max) * 100 : 0;

  return (
    <ProgressPrimitive.Root
      data-slot="progress"
      className={cn(
        'relative flex h-1 w-full items-center overflow-x-hidden rounded-md bg-muted',
        className,
      )}
      value={clamped}
      max={max}
      {...props}
    >
      <ProgressPrimitive.Indicator
        data-slot="progress-indicator"
        className={cn('size-full flex-1 bg-primary transition-all', indeterminate && 'animate-pulse opacity-60')}
        style={{ transform: `translateX(-${indeterminate ? 65 : 100 - percentage}%)` }}
      />
    </ProgressPrimitive.Root>
  );
}

export { Progress };
