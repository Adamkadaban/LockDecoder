import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createServer } from 'vite';
import { samePhoto } from '../src/lib/samePhoto.ts';

async function load(t, module) {
  const cacheDir = await mkdtemp(join(tmpdir(), 'reliability-vite-'));
  const server = await createServer({ configFile: false, cacheDir, optimizeDeps: { noDiscovery: true },
    server: { middlewareMode: true, hmr: false, watch: null } });
  t.after(async () => { await server.close(); await rm(cacheDir, { recursive: true }); });
  return server.ssrLoadModule(module);
}
const loadClient = (t) => load(t, '/src/lib/client.ts');

function stubGlobals(t, values) {
  const saved = Object.keys(values).map(key => [key, Object.getOwnPropertyDescriptor(globalThis, key)]);
  t.after(() => {
    for (const [key, desc] of saved) {
      if (desc) Object.defineProperty(globalThis, key, desc);
      else delete globalThis[key];
    }
  });
  Object.assign(globalThis, values);
}

test('duplicate detection checks content, including the end of a large file', async () => {
  const prefix = new Uint8Array(300_000);
  const photo = new File([prefix, 'a'], 'first.jpg');
  assert.equal(await samePhoto(photo, new File([prefix, 'a'], 'renamed.jpg')), true);
  assert.equal(await samePhoto(photo, new File([prefix, 'b'], 'first.jpg')), false);
});

test('a failed matching worker is not an empty match and a new request can recover', async (t) => {
  const { Decoder } = await loadClient(t);
  let response = 'error';
  class TestWorker {
    postMessage({ id, type }) {
      queueMicrotask(() => {
        if (type === 'init') this.onmessage({ data: { type: 'ready', backend: 'test' } });
        else if (type === 'places') this.onmessage({ data: { type: 'result', id, result: [] } });
        else if (response === 'crash') this.onerror({ message: 'worker stopped' });
        else this.onmessage({ data: response === 'error' ? { id, error: 'failed to match' } : { id, readings: [null, null] } });
      });
    }
    terminate() {}
  }
  stubGlobals(t, { Worker: TestWorker, location: new URL('http://localhost/') });
  const client = new Decoder();
  await client.ready;
  const match = () => client.redecode({ edges: {}, stamp: [] }, 'fixture');
  await assert.rejects(match(), /failed to match/);
  response = 'crash';
  await assert.rejects(match(), /worker stopped/);
  response = 'empty';
  assert.deepEqual((await match()).decodes, []);
});

/** What a matching worker says of a key type: one code and its score, in the edge as traced only. */
function reading(family, codes, util, stamp = 0, shift = 0) {
  const view = { h: new Float64Array(768).fill(1), xtip: 3, xsh: 0, H0: 1, usual: !shift, shift, scale: 1 };
  return [{ family, util, codes: [{ codes, z: stamp, stamp, behind: 0, at: [1, 0, 0], view }], loose: false, line: [0, 0] }, null];
}

/** A worker whose readings of each key type are given. */
function matchWorker(read) {
  return class {
    postMessage({ id, type, family, rough, stamps }) {
      queueMicrotask(() => {
        if (type === 'init') return this.onmessage({ data: { type: 'ready', backend: 'test' } });
        const r = read[family], stamp = stamps?.some((s) => s.digits === r.codes.join('')) ? 10 : 0;
        this.onmessage({ data: rough ? { id, errors: [r.err, null] } : { id, readings: reading(family, r.codes, r.util + stamp, stamp) } });
      });
    }
    terminate() {}
  };
}

test('a look-alike of commoner types is read only when picked or when a stamped code fits it', async (t) => {
  const { Decoder } = await loadClient(t);
  const read = { Y1: { codes: [1, 2, 3, 4, 5], util: -3, err: 0.01 }, LSA5: { codes: [9, 0, 2, 0, 4], util: -2, err: 0.001 } };
  stubGlobals(t, { Worker: matchWorker(read), location: new URL('http://localhost/') });
  const client = new Decoder();
  await client.ready;
  const type = async (family, ...stamp) => (await client.redecode({ edges: {}, stamp: stamp.map((digits) => ({ digits, conf: 0.95 })) }, family)).decodes[0].family;
  assert.equal(await type(['Y1', 'LSA5']), 'Y1');
  assert.equal(await type('LSA5'), 'LSA5');
  assert.equal(await type(['Y1', 'LSA5'], '90204'), 'LSA5');
});

test('a type on the shortlist that a stamp fits does not shut out a likelier one off it', async (t) => {
  const { Decoder } = await loadClient(t);
  const codes = [4, 3, 6, 2, 7, 5], read = { Y2: { codes, util: -9, err: 0.001 }, AM: { codes, util: -5, err: 0.009 } };
  for (const id of ['LW5', 'SC4', 'KW10']) read[id] = { codes: [1, 1, 1, 1, 1, 1], util: -9, err: 0.002 };
  stubGlobals(t, { Worker: matchWorker(read), location: new URL('http://localhost/') });
  const client = new Decoder();
  await client.ready;
  const [best] = (await client.redecode({ edges: {}, stamp: [{ digits: '436275', conf: 0.99 }] }, Object.keys(read))).decodes;
  assert.equal(best.family, 'AM');
});

test('digits on the head can name a type that no edge suggested, in every layout that lacks it', async (t) => {
  const { Decoder } = await loadClient(t);
  const { stampTypes } = await load(t, '/src/lib/decode.ts');
  const stamp = [{ digits: '436275', conf: 0.99 }], [found] = reading('SC4', [4, 3, 6, 2, 7, 5], -5, 10);
  assert.deepEqual(stampTypes(['SC1', 'SC4'], [[], [found]], [], stamp), [['SC4'], []]);
  class LateWorker {
    postMessage({ id, type, rough, stamps }) {
      queueMicrotask(() => this.onmessage({ data: type === 'init' ? { type: 'ready', backend: 'test' } : type === 'places' ? { type: 'result', id, result: [] }
        : rough ? { id, errors: [9, null] } : { id, readings: [stamps ? found : null, null] } }));
    }
    terminate() {}
  }
  stubGlobals(t, { Worker: LateWorker, location: new URL('http://localhost/') });
  const client = new Decoder();
  await client.ready;
  assert.equal((await client.redecode({ edges: {}, stamp }, ['SC4', 'Y2'])).decodes[0]?.codes.join(''), '436275');
});

test('the second reading is drawn where it lies, not where the first does', async (t) => {
  const { together } = await load(t, '/src/lib/decode.ts');
  const side = (codes, util, shift) => reading('SC1', codes, util, 0, shift).slice(0, 1);
  const first = side([2, 5, 1, 6, 4], -3), other = side([3, 6, 2, 7, 5], -3, 0.3);
  first[0].codes.push({ ...first[0].codes[0], codes: [3, 6, 2, 7, 5], z: -6 });
  const [d] = together([first, other], { front: true });
  assert.equal(d.codes.join(''), '36275');
  assert.equal(d.shift, 0.3);
  assert.equal(d.alt.shift, 0);
});

/** The traced edge of a Schlage key in blade heights, its tip farther (k > 0) or nearer than its head. */
function schlageEdge(XS, code, length, k = 0) {
  const top = XS.map((X) => {
    const x = X / (1 - k * X);
    if (x > length) return NaN;
    const cuts = code.map((c, i) => (0.335 - 0.015 * c) / 0.343 + Math.max(0, Math.abs(x - (0.231 + 0.156 * i) / 0.343) - 0.045) * 0.839);
    return Math.min(x < 0 ? 1.22 : 1, x < 0 ? 9 : Math.min(...cuts), 0.42 + 1.2 * (length - x)) / (1 + k * x);
  });
  return { top, bot: top.map((v) => 0 * v), pxPerBh: 90, looks: Array(2).fill([0.45, 0.45, ...Array(18).fill(0.1 / 18)]), front: true };
}

test('the drawn edge keeps to the depth of every cut, and to the traced edge between them', async (t) => {
  const { decode, profilePoints, rootY, stationCropX } = await load(t, '/src/lib/decode.ts'), { XS } = await load(t, '/src/lib/geometry.ts');
  const sharp = schlageEdge(XS, [5, 7, 4, 8, 6], 3.06), edge = { ...sharp, top: sharp.top.map((v, i) => (XS[i] > 0.7 ? Math.min(v, 0.82) : v)) }; // the ridges are worn off
  const [d] = decode(edge, 'SC1');
  assert.equal(d.codes.join(''), '57486');
  const line = (codes) => { const p = profilePoints(d, codes, edge.top); return (x) => p.reduce((a, b) => (Math.abs(b[0] - x) < Math.abs(a[0] - x) ? b : a))[1]; };
  const highest = (points, i) => Math.max(...points.filter(([x]) => x > stationCropX(d, i) && x < stationCropX(d, i + 1)).map(([, y]) => y));
  const near = (a, b, by) => assert.ok(Math.abs(a - b) < by, `${a} is not ${b}`);
  const read = line(d.codes), cut = (i) => stationCropX(d, i), traced = [...edge.top].map((y, i) => [XS[i], y]);
  d.codes.forEach((c, i) => near(read(cut(i)), rootY(d, i, c), 0.002));
  for (let i = 1; i < 4; i++) near(highest(profilePoints(d, d.codes, edge.top), i), highest(traced, i), 0.005);
  for (const c of [2, 9]) { // an edited cut leaves the metal there and nowhere else
    const edited = line(d.codes.with(3, c));
    near(edited(cut(3)), rootY(d, 3, c), 0.002);
    for (const i of [0, 1, 2, 4]) near(edited(cut(i)), read(cut(i)), 0.002);
  }
});

test('digits on the head decide between codes the blade allows, and foreign ones change nothing', async (t) => {
  const { confidence, decode } = await load(t, '/src/lib/decode.ts');
  const { XS } = await load(t, '/src/lib/geometry.ts');
  // Cut .8 step too shallow throughout, as poor copies are.
  const edge = schlageEdge(XS, [2, 5, 1, 6, 4].map((c) => c - 0.8), 3.06);
  const read = (type, ...digits) => {
    const [d] = decode(edge, type, digits.map((s) => ({ digits: s, conf: 0.95 })));
    return `${d.family} ${d.codes.join('')}${d.stamped ? ' stamped' : ''}`;
  };
  const alone = read('SC1');
  assert.notEqual(alone, 'SC1 25164');
  assert.equal(read('SC1', '25164'), 'SC1 25164 stamped');
  assert.equal(read(undefined, '25164'), 'SC1 25164 stamped');
  assert.equal(read('SC1', '5164'), 'SC1 25164'); // the first digit is worn away
  assert.equal(read('SC1', '251644'), 'SC1 25164'); // one is read twice
  assert.equal(read('SC1', '46152'), 'SC1 25164'); // stamped tip first
  assert.equal(read('SC1', '97313', '8005551'), alone);
  // Where the edge fits no code, a number may decide, but nothing confirms it.
  const nonsense = { ...edge, top: XS.map((x) => (x > 3.06 ? NaN : 0.75 + 0.2 * Math.sin(9 * x))) };
  const [d] = decode(nonsense, 'SC1', [{ digits: '27484', conf: 0.99 }]);
  assert.equal(d.codes.join(''), '27484');
  assert.equal(d.stamped, false);
  assert.notEqual(confidence([d]), 'high');
});

test('a stamped 0 is depth 0 or depth 10 where a type has both', async (t) => {
  const { decode, familyById } = await load(t, '/src/lib/decode.ts');
  const { XS } = await load(t, '/src/lib/geometry.ts');
  const f = familyById('LW4'), code = [0, 3, 5, 2, 4], length = f.first + 4 * f.spacing + f.tail;
  // Every cut 1.5 depths too low.
  const top = XS.map((x) => (x > length ? NaN : Math.min(x < 0 ? 1.22 : 1, 0.42 + 1.2 * (length - x),
    ...code.map((c, i) => f.roots[f.codes.indexOf(c)] - 1.5 * f.increment + Math.max(0, Math.abs(x - f.first - i * f.spacing) - f.flat / 2) * f.slope))));
  const [d] = decode({ top, bot: top.map((v) => 0 * v), pxPerBh: 90, front: true }, 'LW4', [{ digits: '03524', conf: 0.95 }]);
  assert.equal(d.codes.join(''), '03524');
});

test('perspective along the blade does not hide the sixth cut of a longer key', async (t) => {
  const { familyById, readType } = await load(t, '/src/lib/decode.ts');
  const { XS } = await load(t, '/src/lib/geometry.ts');
  /** How much better a key fits as one with six cuts than as one with five. */
  const lead = (...key) => {
    const [five, six] = ['SC1', 'SC4'].map((id) => readType(familyById(id), schlageEdge(XS, ...key), false));
    return six.util - five.util;
  };
  const long = [2, 5, 1, 6, 4, 1], flat = lead(long, 3.45);
  for (const k of [-0.03, 0.03]) assert.ok(Math.abs(lead(long, 3.45, k) - flat) < 0.3);
  for (const k of [-0.03, 0.03]) assert.ok(lead(long.slice(0, 5), 3.06, k) < flat - 2);
});

test('a key foreshortened along its blade is read by where the ruler puts the edge', async (t) => {
  const { decode, stationCropX, tipCropX } = await load(t, '/src/lib/decode.ts');
  const { XS } = await load(t, '/src/lib/geometry.ts');
  const code = [2, 5, 1, 6, 4], squeeze = 0.72, flat = schlageEdge(XS, code, 3.06), at = XS.map((x) => x / squeeze);
  const top = at.map((x) => (x > XS[XS.length - 1] || x < XS[0] ? NaN : flat.top[Math.round((x - XS[0]) * 180)])), seen = [...top.keys()].filter((u) => isFinite(top[u]));
  const edge = { ...flat, top, bot: top.map((v) => 0 * v) }, ruler = { x: Float64Array.from(seen, (u) => at[u]), y: Float64Array.from(seen, (u) => top[u]) };
  assert.notEqual(decode(edge, 'SC1')[0].codes.join(''), code.join(''));
  const [d] = decode({ ...edge, ruler }, 'SC1');
  assert.equal(d.codes.join(''), code.join(''));
  // Its cuts are drawn where they are in the photo.
  code.forEach((_, i) => assert.ok(Math.abs(stationCropX(d, i) - ((0.231 + 0.156 * i) / 0.343) * squeeze) < 0.03));
  assert.ok(Math.abs(tipCropX(d) - 3.06 * squeeze) < 0.05);
});

/** The traced edge of a key of type f in blade heights, tip at x = `tip`, its bitting-side shoulder at `step` and all cuts `off` steps too deep. */
function edgeOf(f, XS, code, { tip, step = 0, off = 0 }) {
  const at = (i) => (f.stop === 'tip' ? tip - f.first - (f.pins - 1 - i) * f.spacing : f.first + i * f.spacing);
  const top = XS.map((x) => (x > tip ? NaN : x < step ? 1.22 : Math.min(1, 0.45 + 1.1 * (tip - x),
    ...code.map((c, i) => f.roots[f.codes.indexOf(c)] - off * f.increment + Math.max(0, Math.abs(x - at(i)) - f.flat / 2) * f.slope))));
  return { top, bot: top.map((v) => 0 * v), pxPerBh: 90, front: true };
}

test('the ruler settles how deep a key is whose cuts are placed from the tip', async (t) => {
  const { decode, familyById } = await load(t, '/src/lib/decode.ts');
  const { XS } = await load(t, '/src/lib/geometry.ts');
  const f = familyById('BEST7'), code = [5, 1, 4, 7, 3, 6, 2], first = edgeOf(f, XS, code, { tip: 3.8, off: -0.5 }), x = Float64Array.from(XS.filter((v) => v <= 3.8));
  // Halfway between two depths throughout; the second crop is the one that is read.
  const read = (by) => decode({ ...first, top: first.top.map((v) => v + 0.2), tail: { ...first, ruler: { x, y: Float64Array.from(first.top.slice(0, x.length), (v) => v + by * f.increment) } } }, 'BEST7')[0].codes.join('');
  assert.equal(read(-0.5), '5147362');
  assert.equal(read(0.5), '4036251');
});

test('a six-pin Kwikset key is read whose shoulder lies one cut ahead on the bitting side', async (t) => {
  const { decode, familyById } = await load(t, '/src/lib/decode.ts');
  const { XS } = await load(t, '/src/lib/geometry.ts');
  const f = familyById('KW10'), code = [2, 4, 1, 5, 3, 6], length = f.first + 5 * f.spacing + f.tail, e = edgeOf(f, XS, code, { tip: length - 0.2, step: f.ahead });
  assert.equal(decode(e, 'KW10')[0].codes.join(''), '241536');
  f.ahead = 0;
  assert.notEqual(decode(e, 'KW10')[0].codes.join(''), '241536');
});

test('a maker\'s name on the head speaks for its types, however it was misread, and other words for none', async (t) => {
  const { namesIn } = await load(t, '/src/lib/stamp.ts'), { decode, familyById } = await load(t, '/src/lib/decode.ts');
  const { XS } = await load(t, '/src/lib/geometry.ts');
  assert.deepEqual(namesIn(['KW|LKSET', '25164', 'TITAN']).map((n) => n.types), [['KW1', 'KW10', 'KW1P'], ['KW10']]);
  assert.deepEqual(namesIn(['CHLAGE', 'YAIE']).map((n) => [n.types[0], n.conf > 2.9 && n.conf < 5]), [['SC1', true], ['Y1', true]]);
  assert.deepEqual(namesIn(['DONOTDUPLICATE', 'ILCO', 'USA', 'LE', '1145', 'SCHLIESSTECHNIK', 'MASTERKEY']), []);
  // By the cuts alone a Lockwood key passes for one of a commoner type.
  const f = familyById('LW4'), e = edgeOf(f, XS, [2, 5, 3, 6, 4], { tip: f.first + 4 * f.spacing + f.tail });
  assert.notEqual(decode(e)[0].family, 'LW4');
  assert.equal(decode(e, undefined, namesIn(['L0CKWOOD']))[0].family, 'LW4');
});

test('a key that looks like a mailbox key is of no type, however well some code fits it, and the number of its blank is no code', async (t) => {
  const { digitRuns } = await load(t, '/src/lib/stamp.ts'), { decode, familyById, unlikeAny } = await load(t, '/src/lib/decode.ts');
  const { XS } = await load(t, '/src/lib/geometry.ts'), { LOOKS } = await load(t, '/src/lib/rank.ts');
  const f = familyById('KW1'), e = edgeOf(f, XS, [3, 5, 2, 6, 4], { tip: f.first + 4 * f.spacing + f.tail });
  const like = (id) => [0, 1].map(() => LOOKS.map((k) => (k === id ? 0.93 : 0.07 / (LOOKS.length - 1))));
  assert.equal(familyById('NA5'), undefined);
  assert.equal(unlikeAny(decode({ ...e, looks: like('KW1') })[0]), false);
  assert.equal(unlikeAny(decode({ ...e, looks: like('NA5') })[0]), true);
  assert.deepEqual(['ILCO1646R', '35264'].map(digitRuns), [[], ['35264']]);
});

test('a key of no type in the catalog is told from one that is, however well some code happens to fit it', async (t) => {
  const { decode, familyById, unlikeAny } = await load(t, '/src/lib/decode.ts'), { XS } = await load(t, '/src/lib/geometry.ts');
  const read = (f, code) => decode(edgeOf(f, XS, code, { tip: f.first + 4 * f.spacing + f.tail }))[0];
  const known = familyById('KW1'), foreign = { ...known, first: 0.5, spacing: 0.37, slope: 1.2, flat: 0.05 };
  for (const code of [[3, 5, 2, 6, 4], [4, 2, 6, 3, 5], [2, 5, 3, 6, 1]]) {
    assert.equal(unlikeAny(read(known, code)), false);
    assert.equal(unlikeAny(read(foreign, code)), true);
  }
  const some = read(foreign, [3, 5, 2, 6, 4]);
  assert.equal(unlikeAny({ ...some, stamped: true }), false); // its code is stamped on the head
  assert.equal(unlikeAny({ ...some, util: some.util + 5, named: 5 }), true); // the maker of a known type has others
  assert.equal(unlikeAny({ ...read(known, [3, 5, 2, 6, 4]), behind: 60 }), true); // the number on the head is not what is cut
});

test('of a key seen from the back the type network gets the mirror image, as in training, and the text reader does not', async (t) => {
  const { keyCrop, headCrop, KEY_VIEWS } = await load(t, '/src/lib/stamp.ts'), { PX, Y1 } = await load(t, '/src/lib/geometry.ts');
  // A photo that is white above the middle of the blade and black below, the blade's back down, its tip to the right or left.
  const photo = { width: 700, height: 300, data: new Uint8ClampedArray(700 * 300 * 4).map((_, i) => (i < 700 * 150 * 4 ? 255 : 0)) };
  const crop = (along) => [along / 4, 0, 350 - 128 * along, 0, 0.25, 150 - ((Y1 - 0.5) * PX) / 4], shade = (im, y) => im.data[4 * (y * im.width + (im.width >> 1))];
  for (const along of [1, -1]) {
    const head = headCrop(photo, crop(along));
    for (const view of KEY_VIEWS) {
      const key = keyCrop(photo, crop(along), view, 114);
      assert.deepEqual([shade(key, 60), shade(key, key.height - 60)], [255, 0]);
    }
    assert.deepEqual([shade(head, 150), shade(head, head.height - 150)], along > 0 ? [255, 0] : [0, 255]);
  }
  const beyond = keyCrop(photo, [0.25, 0, 5000, 0, 0.25, 0], KEY_VIEWS[0], 114);
  assert.ok(beyond.data.every((v, i) => v === (i % 4 === 3 ? 255 : 114)));
});

test('a second reading is offered only if it is at least half as likely as the first', async (t) => {
  const { altLimits } = await load(t, '/src/lib/decode.ts');
  const read = (p, altP) => altLimits([{ p, altP, altCodes: [1] }]);
  assert.equal(read(0.6, 0.35), true);
  assert.equal(read(0.7, 0.3), false);
});

test('a doubtful reading gives way to a clearly better one elsewhere in the photo', async (t) => {
  const { Decoder } = await loadClient(t);
  const util = { hole: { SC1: -14, KW1: -14 }, neck: { SC1: -12, KW1: -12 }, key: { SC1: -3, KW1: -20 } }, blur = {}, q = { hole: 0.7, neck: 0.7, key: 0.7 };
  let searched = 0;
  class PlaceWorker {
    postMessage({ id, type, family, rough, edges, pts }) {
      queueMicrotask(() => {
        if (type === 'init') this.onmessage({ data: { type: 'ready', backend: 'test' } });
        else if (type === 'places') { searched++; this.onmessage({ data: { type: 'result', id, result: ['hole', 'neck', 'key'].map((name) => ({ pts: [[name]], q: q[name] })) } }); }
        else if (type === 'place') this.onmessage({ data: { type: 'result', id, result: { edges: { place: pts[0][0], blur: blur[pts[0][0]] }, stamp: [] } } });
        else this.onmessage({ data: rough ? { id, errors: [0.01, null] } : { id, readings: reading(family, [1, 2, 3, 4, 5], util[edges.place][family]) } });
      });
    }
    terminate() {}
  }
  stubGlobals(t, { Worker: PlaceWorker, location: new URL('http://localhost/') });
  const client = new Decoder();
  await client.ready;
  const read = (place) => client.redecode({ edges: { place }, landmarks: [[place]], stamp: [] }, ['SC1', 'KW1']);
  assert.equal((await read('hole')).edges.place, 'key');
  assert.equal((await read('key')).edges.place, 'key');
  assert.equal(searched, 1);
  // A blurred edge or one that looks little like a blade is no better key, whatever its score.
  util.key.SC1 = -8;
  assert.equal((await read('hole')).edges.place, 'key');
  blur.key = 0.25;
  assert.equal((await read('hole')).edges.place, 'hole');
  blur.key = undefined;
  q.key = 0.1;
  assert.equal((await read('hole')).edges.place, 'hole');
  q.key = 0.7;
  util.key.SC1 = -13;
  assert.equal((await read('hole')).edges.place, 'hole');
  // Once the app has moved to another place, that one is what the others have to beat.
  q.hole = 0.9;
  q.neck = 0.2;
  util.neck = { SC1: -9, KW1: -9 };
  util.key.SC1 = -7;
  assert.equal((await read('neck')).edges.place, 'key');
});

test('a read that crashes on the GPU is read again on the CPU, which later photos use', { timeout: 20_000 }, async (t) => {
  const { Decoder } = await loadClient(t);
  const workers = [];
  let cpuFails = false;
  class InferWorker {
    constructor() { workers.push(this); }
    postMessage(msg) {
      queueMicrotask(() => {
        if (msg.type === 'init') {
          this.backend = msg.forceWasm ? 'wasm' : 'webgpu';
          this.onmessage({ data: { type: 'ready', backend: this.backend } });
        } else if (this.backend === 'webgpu') {
          this.onmessage({ data: { type: 'fatal', message: 'memory access out of bounds', backend: 'webgpu' } });
        } else if (cpuFails) {
          this.onmessage({ data: { type: 'error', id: msg.id, message: 'out of memory', backend: 'wasm' } });
        } else {
          this.onmessage({ data: { type: 'result', id: msg.id, result: { found: false, decodes: [], timings: {}, backend: 'wasm' } } });
        }
      });
    }
    terminate() { this.terminated = true; }
  }
  stubGlobals(t, { Worker: InferWorker, location: new URL('http://localhost/'), createImageBitmap: async () => ({}) });
  const client = new Decoder();
  assert.equal(await client.ready, 'webgpu');
  const photo = new Blob(['photo']);
  assert.equal((await client.run(photo)).backend, 'wasm');
  assert.equal(workers.length, 2);
  assert.ok(workers[0].terminated);
  assert.equal((await client.run(photo)).backend, 'wasm');
  cpuFails = true;
  await assert.rejects(client.run(photo), /out of memory/);
  assert.equal(workers.length, 2);
});

/** Inference workers that do as told: `start` and `read` get the worker, how many there are and what it was asked, and make it
 * answer, die or keep silent. */
function inferenceWorkers(t, start, read) {
  const workers = [];
  class InferWorker {
    constructor() { workers.push(this); }
    postMessage(msg) {
      if (msg.type === 'init') queueMicrotask(() => start(this, workers.length, msg));
      else if (msg.type !== 'visible') queueMicrotask(() => read(this, workers.length, msg));
    }
    ready(backend) { this.onmessage({ data: { type: 'ready', backend } }); }
    found(id) { this.onmessage({ data: { type: 'result', id, result: { found: false, decodes: [], timings: {}, backend: 'wasm' } } }); }
    die() { if (!this.terminated) this.onerror({ message: 'worker stopped' }); }
    terminate() { this.terminated = true; }
  }
  stubGlobals(t, { Worker: InferWorker, location: new URL('http://localhost/'), createImageBitmap: async (file) => { if (!file.size) throw new Error('no photo'); return {}; } });
  return workers;
}
const PHOTO = new Blob(['photo']);

test('a decoder that does not start on the GPU starts on the CPU, and reads the photo that waits for it', async (t) => {
  const { Decoder } = await loadClient(t);
  const workers = inferenceWorkers(t, (w, n) => (n === 1 ? w.onmessage({ data: { type: 'error', message: 'no device', backend: 'webgpu' } }) : w.ready('wasm')), (w, n, { id }) => w.found(id));
  const client = new Decoder(), states = [];
  client.on((m) => { if (m.type === 'state') states.push(m.state); });
  assert.equal((await client.run(PHOTO)).backend, 'wasm');
  assert.equal(await client.ready, 'wasm');
  assert.deepEqual(states, ['ready']);
  assert.equal(workers.length, 2);
});

test('a decoder that starts neither on the GPU nor on the CPU is given up', async (t) => {
  const { Decoder } = await loadClient(t);
  const workers = inferenceWorkers(t, (w) => w.onmessage({ data: { type: 'error', message: 'out of memory', backend: 'wasm' } }), () => {});
  await assert.rejects(new Decoder().run(PHOTO), /out of memory/);
  assert.equal(workers.length, 2);
});

test('the key type can be changed when the networks are gone', async (t) => {
  const { Decoder } = await loadClient(t);
  const workers = inferenceWorkers(t, (w, n) => { if (n === 1) w.ready('wasm'); }, (w, n, { id }) => w.onmessage({ data: { id, readings: reading('SC1', [1, 2, 3, 4, 5], 0) } }));
  const client = new Decoder();
  await client.ready;
  workers[0].die();
  assert.equal((await client.redecode({ edges: {}, stamp: [] }, 'SC1')).decodes[0].codes.join(''), '12345');
});

test('a decoder that dies without a word while it starts is given up', async (t) => {
  const { Decoder } = await loadClient(t);
  t.mock.timers.enable({ apis: ['setInterval'] });
  inferenceWorkers(t, (w, n) => { if (n > 1) w.ready('wasm'); }, () => {});
  const client = new Decoder();
  t.mock.timers.tick(121_000);
  assert.equal(await client.ready, 'wasm');
});

test('a file that is no photo is told while the decoder is still loading', async (t) => {
  const { Decoder } = await loadClient(t);
  inferenceWorkers(t, () => {}, () => {});
  const client = new Decoder();
  await assert.rejects(client.run(new Blob([])), { kind: 'photo' });
  client.engine.end('The test is over.', 'gone');
});

test('a browser with WebAssembly switched off is told from one that is too old for it', async (t) => {
  const { Decoder } = await loadClient(t);
  const workers = inferenceWorkers(t, (w) => w.ready('wasm'), () => {});
  stubGlobals(t, { WebAssembly: { validate: () => false } });
  await assert.rejects(new Decoder().ready, { kind: 'outdated' });
  globalThis.WebAssembly = undefined;
  await assert.rejects(new Decoder().ready, { kind: 'unsupported' });
  assert.equal(workers.length, 0);
});

test('a decoder that died is started again by the next attempt, and requests that fail with it share its successor', async (t) => {
  const { Decoder } = await loadClient(t);
  let dies = (n) => n <= 2;
  const workers = inferenceWorkers(t, (w) => w.ready('wasm'), (w, n, { id }) => (dies(n) ? w.die() : w.found(id)));
  const client = new Decoder();
  await assert.rejects(client.run(PHOTO), { kind: 'stopped' });
  assert.equal(workers.length, 2);
  assert.equal((await client.run(PHOTO)).found, false);
  assert.equal(workers.length, 3);
  dies = (n) => n === 3;
  await Promise.all([client.run(PHOTO), client.run(PHOTO)]);
  assert.equal(workers.length, 4);
});

/** A site that serves one file in pieces and can fail, and the browser's cache for them. */
async function fileServer(t) {
  const { Files, setVisible } = await load(t, '/src/lib/files.ts');
  const data = Uint8Array.from({ length: 2500 }, (_, i) => i % 251);
  const sha256 = [...new Uint8Array(await crypto.subtle.digest('SHA-256', data))].map((v) => v.toString(16).padStart(2, '0')).join('');
  const list = { piece: 1000, files: { net: { id: 'net-1', bytes: 2500, sent: 1249, sha256 } } };
  const kept = new Map(), site = { asked: [], answer: (i, body) => new Response(body) };
  t.after(() => setVisible(true));
  stubGlobals(t, {
    caches: { open: async () => ({
      match: async (url) => (kept.has(url) ? new Response(kept.get(url)) : undefined),
      put: async (url, res) => { kept.set(url, await res.arrayBuffer()); },
      delete: async (url) => kept.delete(url), keys: async () => [...kept.keys()].map((url) => ({ url })),
    }) },
    fetch: async (url) => {
      const i = Number(/-(\d+)\.bin$/.exec(url)[1]);
      site.asked.push(i);
      return site.answer(i, data.slice(i * 1000, (i + 1) * 1000));
    },
  });
  const progress = [], open = () => new Files('http://site/', (p) => progress.push(p), list);
  return { data, kept, site, progress, open, setVisible };
}
/** Lets everything that waits for a pause go on, `n` times. */
async function skipPauses(t, n) {
  for (let i = 0; i < n; i++) { await new Promise((r) => setImmediate(r)); await new Promise((r) => setImmediate(r)); t.mock.timers.tick(15_000); }
}

test('a download that is cut off goes on where it stopped, and later visits download nothing', async (t) => {
  const { data, site, progress, open } = await fileServer(t);
  t.mock.timers.enable({ apis: ['setTimeout'] });
  site.answer = (i, body) => { if (i === 1) throw new TypeError('network error'); return new Response(body); };
  const files = open();
  files.expect(['net']);
  const failed = assert.rejects(files.get('net'), { gone: false });
  await skipPauses(t, 12);
  await failed;
  assert.deepEqual([...new Set(site.asked)].sort(), [0, 1, 2]);
  assert.ok(progress.at(-1).waiting);
  assert.equal(Math.round(progress.at(-1).done), 749); // two of the three pieces, as sent

  site.asked = [];
  site.answer = (i, body) => new Response(body);
  const later = open();
  later.expect(['net']);
  assert.deepEqual(await later.get('net'), data);
  assert.deepEqual(site.asked, [1]);
  assert.equal(progress.at(-1).done, 1249);
  site.asked = [];
  assert.deepEqual(await open().get('net'), data);
  assert.deepEqual(site.asked, []);
});

test('attempts at a download that fail while the page is hidden do not count', async (t) => {
  const { data, site, open, setVisible } = await fileServer(t);
  t.mock.timers.enable({ apis: ['setTimeout'] });
  let down = true;
  site.answer = (i, body) => { if (down) throw new TypeError('network error'); return new Response(body); };
  setVisible(false);
  const file = open().get('net');
  await skipPauses(t, 30);
  down = false;
  setVisible(true); // ends the pause at once
  assert.deepEqual(await file, data);
});

test('a damaged download is fetched again, and files the site no longer has are reported as gone', async (t) => {
  const { data, kept, site, open } = await fileServer(t);
  kept.set('http://site/parts/net-1-0.bin', new Uint8Array(1000).buffer);
  assert.deepEqual(await open().get('net'), data);
  assert.deepEqual(site.asked, [1, 2, 0, 1, 2]);
  kept.clear();
  site.answer = () => new Response('', { status: 404 });
  await assert.rejects(open().get('net'), { gone: true });
});

test('a matching worker that dies is replaced and asked again', async (t) => {
  const { Decoder } = await loadClient(t);
  let died = 0;
  class TestWorker {
    postMessage({ id, type }) {
      queueMicrotask(() => {
        if (type === 'init') this.onmessage({ data: { type: 'ready', backend: 'wasm' } });
        else if (type === 'places') this.onmessage({ data: { type: 'result', id, result: [] } });
        else if (!died++) this.onerror({ message: 'out of memory' });
        else this.onmessage({ data: { id, readings: [null, null] } });
      });
    }
    terminate() {}
  }
  stubGlobals(t, { Worker: TestWorker, location: new URL('http://localhost/') });
  const client = new Decoder();
  await client.ready;
  assert.deepEqual((await client.redecode({ edges: {}, stamp: [] }, 'fixture')).decodes, []);
  assert.equal(died, 2);
});
