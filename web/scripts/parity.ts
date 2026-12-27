// Decodes cached photos (JSON from train/export_parity.py) with the browser decoder, for parity
// checks against train/decode.py. usage: node parity_check.mjs IN.json OUT.json
import { readFileSync, writeFileSync } from 'node:fs';
import { confidence, decode, probability } from '../src/lib/decode';
import { edgesOf } from './cases';

const cases = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const out = cases.map((c: any) => {
  const e = edgesOf(c), t0 = performance.now(), auto = decode(e), t1 = performance.now(), given = decode(e, c.family)[0];
  return { name: c.name, auto: auto.slice(0, 3).map((d) => [d.family, d.codes, d.util]), given: given?.codes, alt: given?.altCodes, stations: given?.stations,
    margins: given?.margins, tier: confidence(auto), p: probability(auto), ms_auto: Math.round(t1 - t0), ms_given: Math.round(performance.now() - t1) };
});
writeFileSync(process.argv[3], JSON.stringify(out));
