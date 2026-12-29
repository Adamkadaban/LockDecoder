// Times photos in Chrome on an adb-connected Android phone over the DevTools protocol, and logs what goes wrong there.
// usage: adb forward tcp:9333 localabstract:chrome_devtools_remote
//        node scripts/phone.mjs [--cold] [--loads N] [--profile] [--host H:P] URL PHOTO [PHOTO ...]
// URL should include ?debug (the timing line is printed per photo). For a local build, serve it with
// npx vite preview --port 5194 and adb reverse tcp:5194 tcp:5194, and use http://localhost:5194/?debug.
// --cold loads the app as on a first visit: it clears this site's service worker and cache storage, nothing else, and passes
// by the browser's cache in its own tab. --profile prints where the workers spend their time (build with --minify false).
// --host drives another browser, such as a headless one with --js-flags=--disable-optimizing-compilers, which is how Chrome
// runs with "JavaScript optimization & security" set to security.
// It works in a new tab of its own and closes it; it never asks the browser about other tabs.
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';

const args = process.argv.slice(2);
const cold = args.includes('--cold');
const option = (name, otherwise) => (args.includes(name) ? args[args.indexOf(name) + 1] : otherwise);
const loads = Number(option('--loads', 1)), profile = args.includes('--profile');
const [url, ...photos] = args.filter((a, i) => !a.startsWith('--') && !['--loads', '--host'].includes(args[i - 1]));
const HOST = option('--host', '127.0.0.1:9333'), phone = !args.includes('--host');
const origin = new URL(url).origin;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function connect(address) {
  const ws = new WebSocket(address);
  const waiting = new Map();
  const listeners = [];
  let id = 0;
  ws.onmessage = (m) => {
    const d = JSON.parse(m.data);
    if (d.id) { waiting.get(d.id)?.(d); waiting.delete(d.id); } else for (const f of listeners) f(d);
  };
  return new Promise((resolve, reject) => {
    ws.onerror = () => reject(new Error(`no connection to ${address}`));
    ws.onopen = () => resolve({
      close: () => ws.close(),
      on: (f) => listeners.push(f),
      send: (method, params = {}, sessionId) => new Promise((r) => { waiting.set(++id, r); ws.send(JSON.stringify({ id, method, params, sessionId })); }),
    });
  });
}

if (phone) execFileSync('adb', ['shell', 'am', 'start', '-n', 'com.android.chrome/com.google.android.apps.chrome.Main'], { stdio: 'ignore' });
await sleep(1500);
const browser = await connect((await (await fetch(`http://${HOST}/json/version`)).json()).webSocketDebuggerUrl);
const created = await browser.send('Target.createTarget', { url: 'about:blank' });
const targetId = created.result?.targetId;
if (!targetId) throw new Error(JSON.stringify(created.error ?? created));

let T = Date.now();
const log = (...a) => console.log(((Date.now() - T) / 1000).toFixed(1).padStart(6), ...a);
let tab;
for (let i = 0; i < 40 && !tab; i++) tab = await connect(`ws://${HOST}/devtools/page/${targetId}`).catch(() => sleep(250));
if (!tab) throw new Error('the new tab did not answer');

const names = new Map(), profiled = new Set();
const net = new Map();
tab.on(({ method, params: p, sessionId }) => {
  const who = sessionId ? names.get(sessionId) ?? 'worker' : 'page';
  if (method === 'Target.attachedToTarget') {
    names.set(p.sessionId, `${p.targetInfo.type} ${p.targetInfo.url.split('/').pop().slice(0, 30)}`);
    for (const m of ['Runtime.enable', 'Network.enable']) tab.send(m, {}, p.sessionId);
    if (cold) tab.send('Network.setCacheDisabled', { cacheDisabled: true }, p.sessionId);
    if (profile && p.targetInfo.type === 'worker') { profiled.add(p.sessionId); tab.send('Profiler.enable', {}, p.sessionId); tab.send('Profiler.setSamplingInterval', { interval: 1000 }, p.sessionId); tab.send('Profiler.start', {}, p.sessionId); }
    tab.send('Runtime.runIfWaitingForDebugger', {}, p.sessionId);
  } else if (method === 'Runtime.consoleAPICalled' && p.type !== 'debug') log(who, `console.${p.type}`, p.args.map((a) => a.value ?? a.description).join(' ').slice(0, 500));
  else if (method === 'Runtime.exceptionThrown') log(who, 'EXCEPTION', (p.exceptionDetails.exception?.description ?? p.exceptionDetails.text).slice(0, 800));
  else if (method === 'Log.entryAdded') log(who, 'log', p.entry.level, p.entry.text.slice(0, 300), p.entry.url ?? '');
  else if (method === 'Inspector.targetCrashed') log(who, 'CRASHED');
  else if (method === 'Page.frameNavigated' && !p.frame.parentId) log(who, 'navigated', p.frame.url);
  else if (method === 'Network.responseReceived') net.set(p.requestId, { url: p.response.url, status: p.response.status, disk: p.response.fromDiskCache, sw: p.response.fromServiceWorker });
  else if (method === 'Network.loadingFinished' && /\.(bin|wasm|m?js)$/.test(net.get(p.requestId)?.url ?? '')) {
    const q = net.get(p.requestId);
    log(who, 'got', q.url.split('/').pop().slice(0, 48), q.status, `${(p.encodedDataLength / 1e6).toFixed(2)} MB`, q.disk ? '(disk cache)' : '', q.sw ? '(service worker)' : '');
  } else if (method === 'Network.loadingFailed') log(who, 'NOT LOADED', net.get(p.requestId)?.url ?? '', p.errorText, p.canceled ? '(canceled)' : '');
});

const ev = async (expression) => (await tab.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true })).result?.result?.value;
const until = async (expression, ms) => {
  const t = Date.now();
  while (Date.now() - t < ms) { if (await ev(expression)) return true; await sleep(200); }
  return false;
};
const text = (selector) => ev(`document.querySelector(${JSON.stringify(selector)})?.innerText?.trim().replace(/\\s*\\n+\\s*/g, ' / ') ?? ''`);

try {
  for (const m of ['Page.enable', 'Runtime.enable', 'Log.enable', 'Network.enable', 'Inspector.enable']) await tab.send(m);
  await tab.send('Target.setAutoAttach', { autoAttach: true, waitForDebuggerOnStart: cold || profile, flatten: true });
  if (cold) {
    await tab.send('Storage.clearDataForOrigin', { origin, storageTypes: 'service_workers,cache_storage' });
    await tab.send('Network.setCacheDisabled', { cacheDisabled: true });
  }
  for (let n = 1; n <= loads; n++) {
    T = Date.now();
    console.log(`===== load ${n}${cold ? ' (cold)' : ''}: ${url}`);
    await tab.send('Page.navigate', { url });
    const ok = await until(`!!document.querySelector('.status[data-ready="true"]') || !!document.querySelector('.problem')`, 240000);
    log(ok ? 'settled' : 'NOT READY', '| status:', await text('.status'), '| problem:', await text('.problem'), '| isolated', await ev('crossOriginIsolated'));
  }
  console.log('gpu', await ev(`(async () => { const a = await navigator.gpu?.requestAdapter(); if (!a) return navigator.gpu ? 'navigator.gpu but no adapter' : 'no navigator.gpu'; return [a.info?.vendor, a.info?.architecture, a.info?.description].join(' '); })()`));
  console.log('memory', await ev(`navigator.deviceMemory + ' GB or more, cores ' + navigator.hardwareConcurrency`));
  console.log('plain JS loop, ms:', await ev(`(() => { const t = performance.now(); let s = 0; for (let i = 0; i < 5e7; i++) s = (s + i * 3) | 0; return Math.round(performance.now() - t) + (s === 1 ? ' ' : ''); })()`));
  if (phone) console.log('screen kept on:', await ev(`navigator.wakeLock.request('screen').then(() => true, (e) => String(e))`));
  const report = async (title) => {
    const total = new Map();
    for (const id of profiled) {
      const { result } = await tab.send('Profiler.stop', {}, id);
      if (!result?.profile) continue;
      const { nodes, samples, timeDeltas } = result.profile, by = new Map(nodes.map((n) => [n.id, n]));
      samples.forEach((s, i) => { const f = by.get(s).callFrame, k = `${names.get(id).split('-')[0].replace('worker ', '')}  ${f.functionName || '(anonymous)'}  ${f.url.split('/').pop().slice(0, 24)}:${f.lineNumber + 1}`; total.set(k, (total.get(k) ?? 0) + (timeDeltas[i] ?? 0) / 1000); });
    }
    console.log(`--- ${title}: ms by function, all workers of a kind together`);
    for (const [k, v] of [...total].filter(([k]) => !/\(idle\)|\(program\)/.test(k)).sort((a, b) => b[1] - a[1]).slice(0, 34)) console.log(String(Math.round(v)).padStart(8), k);
  };
  if (profile) { await report('loading'); for (const id of profiled) await tab.send('Profiler.start', {}, id); }
  for (const f of photos) {
    const name = f.split('/').pop();
    const type = f.endsWith('.png') ? 'image/png' : 'image/jpeg';
    T = Date.now();
    console.log(`===== photo ${name}`);
    await ev(`(() => { const bin = atob(${JSON.stringify(readFileSync(f).toString('base64'))}); const a = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) a[i] = bin.charCodeAt(i);
      const dt = new DataTransfer(); dt.items.add(new File([a], ${JSON.stringify(name)}, { type: ${JSON.stringify(type)} }));
      const input = document.querySelector('input[type=file]:not([capture])'); input.files = dt.files; input.dispatchEvent(new Event('change', { bubbles: true })); return true; })()`);
    const ok = await until(`!!(document.querySelector('.code, .problem, .unread'))`, 240000);
    await sleep(600);
    log(ok ? 'done' : 'TIMEOUT', '| code', await ev(`[...document.querySelectorAll('.code .digit')].map((d) => d.textContent).join('')`), '| type', await ev(`document.querySelector('.kind select')?.selectedOptions[0]?.textContent.trim() ?? ''`), '| verdict', await text('.verdict'), '| problem:', await text('.problem'), '| details:', await ev(`document.querySelector('.problem details')?.textContent ?? ''`));
    log('debug:', await text('.debug'));
    if (profile) { await report(name); for (const id of profiled) await tab.send('Profiler.start', {}, id); }
    await ev(`[...document.querySelectorAll('button')].find((b) => /new photo|another photo/i.test(b.textContent))?.click()`);
    await sleep(500);
  }
} finally {
  tab.close();
  await browser.send('Target.closeTarget', { targetId });
  browser.close();
}
