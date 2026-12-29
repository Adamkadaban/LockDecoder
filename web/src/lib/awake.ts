// Keeps the screen on while the app works: a phone that locks cuts its download and slows it to a crawl.
let lock: WakeLockSentinel | null = null;
let wanted = false;

async function take(): Promise<void> {
  if (!wanted || lock || document.visibilityState !== 'visible') return;
  try {
    const l = await navigator.wakeLock.request('screen');
    if (!wanted || lock) return void l.release();
    lock = l;
    l.onrelease = () => { if (lock === l) lock = null; }; // the browser lets go of it when the page is hidden
  } catch { /* not supported, or refused to save power */ }
}

export function keepAwake(on: boolean): void {
  wanted = on;
  if (on) take();
  else { lock?.release().catch(() => {}); lock = null; }
}

if (typeof document !== 'undefined') document.addEventListener('visibilitychange', take);
