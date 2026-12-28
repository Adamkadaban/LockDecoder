// Browser decoder against Python on exported cases: runs scripts/parity.ts through Vite's module
// loader (TypeScript, no build) and compares the automatic decode, type-given decode and tier.
// usage: node scripts/parity_check.mjs IN.json   (IN from train/export_parity.py)
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createServer } from 'vite';

const input = process.argv[2];
const dir = await mkdtemp(join(tmpdir(), 'parity-'));
const out = join(dir, 'out.json');
const server = await createServer({ configFile: false, cacheDir: join(dir, 'vite'), optimizeDeps: { noDiscovery: true },
  server: { middlewareMode: true, hmr: false, watch: null } });
try {
  process.argv = [process.argv[0], 'parity.ts', input, out];
  await server.ssrLoadModule('/scripts/parity.ts');
  const py = JSON.parse(await readFile(input, 'utf8'));
  const ts = new Map(JSON.parse(await readFile(out, 'utf8')).map((r) => [r.name, r]));
  let bad = 0, ms = 0, util = 0;
  const far = (a, b) => (a && b ? Math.max(...a.map((v, i) => Math.abs(v - b[i]))) : a || b ? 9 : 0);
  for (const c of py) {
    const t = ts.get(c.name), one = (r) => (r ? r[0] + ' ' + r[1].join('') : '-');
    ms += t.ms_auto;
    if (c.py_auto[0] && t.auto[0]) util = Math.max(util, ...[2, 3].map((i) => Math.abs(c.py_auto[0][i] - t.auto[0][i])));
    const ok = one(c.py_auto[0]) === one(t.auto[0]) && JSON.stringify(c.py_given ?? null) === JSON.stringify(t.given ?? null)
      && JSON.stringify(c.py_alt ?? null) === JSON.stringify(t.alt ?? null) && c.py_tier === t.tier && c.py_stamped.join() === t.stamped.join() && Math.abs(c.py_p - t.p) < 0.01
      && far(c.py_stations, t.stations) < 1e-6 && far(c.py_margins, t.margins) < 1e-4;
    if (!ok) {
      bad++;
      console.log('MISMATCH', c.name, 'auto', one(c.py_auto[0]), '/', one(t.auto[0]), 'given', c.py_given?.join(''), '/', t.given?.join(''), 'runner-up',
        c.py_alt?.join(''), '/', t.alt?.join(''), 'tier', c.py_tier, '/', t.tier, 'probability', c.py_p.toFixed(4), '/', t.p.toFixed(4),
        'stations', far(c.py_stations, t.stations).toExponential(1), 'margins', far(c.py_margins, t.margins).toExponential(1));
    }
  }
  console.log(py.length - bad, 'of', py.length, 'cases agree (automatic and type-given reading, runner-up, stamp, tier, probability, cut positions and margins);',
    'largest score difference', util.toExponential(1) + ';', Math.round(ms / py.length), 'ms per automatic reading on one thread');
  process.exitCode = bad ? 1 : 0;
} finally {
  await server.close();
  await rm(dir, { recursive: true });
}
