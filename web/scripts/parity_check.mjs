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
  let bad = 0;
  for (const c of py) {
    const t = ts.get(c.name);
    const autoPy = c.py_auto[0] ? `${c.py_auto[0][0]} ${c.py_auto[0][1].join('')}` : '-';
    const autoTs = t.auto[0] ? `${t.auto[0][0]} ${t.auto[0][1].join('')}` : '-';
    const ok = autoPy === autoTs && JSON.stringify(c.py_given ?? null) === JSON.stringify(t.given ?? null) && c.py_tier === t.tier
      && Math.abs(c.py_p - t.p) < 0.01;
    if (!ok) {
      bad++;
      console.log(`MISMATCH ${c.name}: auto ${autoPy} / ${autoTs}, given ${c.py_given} / ${t.given}, tier ${c.py_tier} / ${t.tier}, probability ${c.py_p} / ${t.p}`);
    }
  }
  console.log(`${py.length - bad} of ${py.length} cases agree (automatic decode, type-given decode, tier and probability)`);
  process.exitCode = bad ? 1 : 0;
} finally {
  await server.close();
  await rm(dir, { recursive: true });
}
