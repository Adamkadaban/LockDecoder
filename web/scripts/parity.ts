// Decodes cached profiles (JSON from train/export_parity.py) with the browser decoder, for parity
// checks against train/decode.py. usage: node parity.mjs IN.json OUT.json
import { readFileSync, writeFileSync } from 'node:fs';
import { confidence, decode, probability, withHead } from '../src/lib/decode';

const cases = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const out = cases.map((c: any) => {
  const top = Float64Array.from(c.top.map((v: number | null) => (v === null ? NaN : v)));
  const bot = Float64Array.from(c.bot.map((v: number | null) => (v === null ? NaN : v)));
  const t0 = performance.now();
  const opts = { farOffset: c.far_offset ?? null };
  const auto = withHead(decode(top, bot, undefined, true, c.ppb, opts), c.head);
  const t1 = performance.now();
  const given = decode(top, bot, c.family, true, c.ppb, opts);
  return { name: c.name, auto: auto.slice(0, 3).map((d) => [d.family, d.codes, +d.util.toFixed(4)]),
    given: given[0]?.codes, tier: confidence(auto), p: probability(auto), ms_auto: Math.round(t1 - t0), ms_given: Math.round(performance.now() - t1) };
});
writeFileSync(process.argv[3], JSON.stringify(out));
