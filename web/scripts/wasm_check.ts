// Decodes exported cases with the TypeScript inner loops and with WebAssembly, and checks that every result is the same: codes,
// runners-up and tiers, and scores and probabilities within .001 (the search runs in single precision). Run by
// scripts/wasm_check.mjs.
import { readFileSync } from 'node:fs';
import { confidence, decode } from '../src/lib/decode';
import { edgesOf } from './cases';
import { setWasm, wasmActive } from '../src/lib/core';

const cases = JSON.parse(readFileSync(process.argv[2], 'utf8'));
let bad = 0, tJs = 0, tWasm = 0, far = 0;
const run = (c: any, wasm: boolean) => {
  setWasm(wasm);
  const e = edgesOf(c), t0 = performance.now();
  const auto = decode(e), given = decode(e, c.family);
  const ms = performance.now() - t0;
  const key = JSON.stringify([auto.map((d) => [d.family, d.codes, d.altCodes ?? null]), given.map((d) => d.codes), confidence(auto)]);
  const scores = [...auto, ...given].flatMap((d) => [d.util, d.p, d.altP]);
  return { key, scores, ms };
};
setWasm(true);
if (!wasmActive()) throw new Error('WebAssembly core did not load');
for (const c of cases) {
  const js = run(c, false), wa = run(c, true);
  tJs += js.ms; tWasm += wa.ms;
  const off = js.key === wa.key ? Math.max(...js.scores.map((v, i) => Math.abs(v - wa.scores[i]) || 0)) : Infinity;
  if (off > 1e-3) { bad++; console.log(`DIFFERS ${c.name} ${off}`); } else far = Math.max(far, off);
}
console.log(`${cases.length - bad} of ${cases.length} cases the same, scores within ${far.toExponential(1)}; TypeScript ${(tJs / 1000).toFixed(1)} s, WebAssembly ${(tWasm / 1000).toFixed(1)} s (${(tJs / tWasm).toFixed(2)}x)`);
if (bad) process.exitCode = 1;
