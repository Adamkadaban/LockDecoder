// Decodes exported cases with the JavaScript Viterbi pass and with WebAssembly, and checks that every
// result is identical (codes, scores to the last bit, tiers). Run by scripts/wasm_check.mjs.
import { readFileSync } from 'node:fs';
import { confidence, decode } from '../src/lib/decode';
import { setWasm, wasmActive } from '../src/lib/dp';

const cases = JSON.parse(readFileSync(process.argv[2], 'utf8'));
let bad = 0, tJs = 0, tWasm = 0;
const run = (c: any, wasm: boolean) => {
  setWasm(wasm);
  const top = Float64Array.from(c.top.map((v: number | null) => (v === null ? NaN : v)));
  const bot = Float64Array.from(c.bot.map((v: number | null) => (v === null ? NaN : v)));
  const opts = { farOffset: c.far_offset ?? null };
  const t0 = performance.now();
  const auto = decode(top, bot, undefined, true, c.ppb, opts);
  const given = decode(top, bot, c.family, true, c.ppb, opts);
  const ms = performance.now() - t0;
  const key = JSON.stringify([auto.map((d) => [d.family, d.codes, d.score, d.altCodes ?? null, d.altMargin ?? null]),
    given.map((d) => [d.codes, d.score]), confidence(auto, c.ppb)]);
  return { key, ms };
};
setWasm(true);
if (!wasmActive()) throw new Error('WebAssembly core did not load');
for (const c of cases) {
  const js = run(c, false), wa = run(c, true);
  tJs += js.ms; tWasm += wa.ms;
  if (js.key !== wa.key) { bad++; console.log(`DIFFERS ${c.name}`); }
}
console.log(`${cases.length - bad} of ${cases.length} cases identical; JavaScript ${(tJs / 1000).toFixed(1)} s, WebAssembly ${(tWasm / 1000).toFixed(1)} s (${(tJs / tWasm).toFixed(2)}x)`);
if (bad) process.exitCode = 1;
