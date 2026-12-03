// Times photos in Chrome on an adb-connected Android phone, over the DevTools protocol.
// usage: adb forward tcp:9333 localabstract:chrome_devtools_remote
//        node scripts/phone.mjs URL PHOTO [PHOTO ...]
// URL should include ?debug (the timing line is printed per photo). For a local build, serve it with
// npx vite preview --port 5194 and adb reverse tcp:5194 tcp:5194, and use http://localhost:5194/?debug.
// The script opens the URL in a new tab, attaches only to that tab and closes it when done.
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
const BASE = 'http://127.0.0.1:9333';
const [url, ...photos] = process.argv.slice(2);
// Bring Chrome to the front (it will not create tabs from the background), then create a new tab over
// the browser-level connection: a tab that did not exist before, closed again at the end.
execFileSync('adb', ['shell', 'am', 'start', '-n', 'com.android.chrome/com.google.android.apps.chrome.Main'], { stdio: 'ignore' });
await new Promise((r) => setTimeout(r, 1500));
const bws = new WebSocket((await (await fetch(`${BASE}/json/version`)).json()).webSocketDebuggerUrl);
await new Promise((r, j) => { bws.onopen = r; bws.onerror = j; });
const created = await new Promise((r) => { bws.onmessage = (m) => r(JSON.parse(m.data)); bws.send(JSON.stringify({ id: 1, method: 'Target.createTarget', params: { url: 'about:blank' } })); });
bws.close();
const targetId = created.result?.targetId;
if (!targetId) throw new Error(`could not create a tab: ${JSON.stringify(created.error ?? created)}`);
let tab;
for (let i = 0; i < 40 && !tab; i++) {
  tab = (await (await fetch(`${BASE}/json/list`)).json()).find((t) => t.id === targetId);
  if (!tab) await new Promise((r) => setTimeout(r, 250));
}
if (!tab) throw new Error('created tab not listed');
const ws = new WebSocket(tab.webSocketDebuggerUrl);
await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
let id = 0; const waiting = new Map();
ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && waiting.has(d.id)) { waiting.get(d.id)(d); waiting.delete(d.id); } };
const send = (method, params = {}) => new Promise((r) => { const i = ++id; waiting.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const evaluate = async (expr) => (await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const until = async (expr, ms) => { const t = Date.now(); while (Date.now() - t < ms) { if (await evaluate(expr)) return true; await sleep(250); } return false; };
try {
  const t0 = Date.now();
  await send('Page.enable');
  await send('Page.navigate', { url });
  await until(`!!document.querySelector('.status[data-ready="true"]')`, 300000);
  console.log('ready after', ((Date.now() - t0) / 1000).toFixed(1), 's; isolated', await evaluate('crossOriginIsolated'));
  console.log('gpu', await evaluate(`(async () => { const a = await navigator.gpu?.requestAdapter(); if (!a) return 'none';
    const i = a.info ?? {}; return JSON.stringify({ vendor: i.vendor, architecture: i.architecture, device: i.device,
      description: i.description, subgroups: [i.subgroupMinSize, i.subgroupMaxSize], f16: a.features.has('shader-f16'),
      features: [...a.features].join(','), maxInvocations: a.limits.maxComputeInvocationsPerWorkgroup }); })()`));
  await sleep(8000);
  for (const f of photos) {
    const b64 = readFileSync(f).toString('base64');
    const name = f.split('/').pop(), type = f.endsWith('.png') ? 'image/png' : 'image/jpeg';
    const s = Date.now();
    await evaluate(`(() => { document.querySelector('.debug')?.remove();
      const bin = atob(${JSON.stringify(b64)}); const a = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) a[i] = bin.charCodeAt(i);
      const dt = new DataTransfer(); dt.items.add(new File([a], ${JSON.stringify(name)}, { type: ${JSON.stringify(type)} }));
      const input = document.querySelector('input[type=file]:not([capture])'); input.files = dt.files;
      input.dispatchEvent(new Event('change', { bubbles: true })); return true; })()`);
    const ok = await until(`!!(document.querySelector('.debug') || document.querySelector('.problem'))`, 300000);
    const code = await evaluate(`[...document.querySelectorAll('.code .digit')].map((d) => d.textContent).join('')`);
    console.log(name, ((Date.now() - s) / 1000).toFixed(1) + 's', ok ? code : 'TIMEOUT', '|', await evaluate(`document.querySelector('.debug')?.textContent ?? ''`));
  }
} finally {
  ws.close();
  await fetch(`${BASE}/json/close/${tab.id}`);
}
