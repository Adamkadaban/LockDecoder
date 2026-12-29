// The decoder's inner loops in WebAssembly with SIMD (wasm/dpcore.c), shared by dp.ts and rank.ts. They do the same arithmetic as
// the TypeScript beside their calls, several times faster, and far faster still in browsers whose JavaScript optimizer is
// switched off. Instantiated on first use, in a worker or Node; null where unavailable.
import { DPCORE_WASM } from './dpcore.wasm';

const DOUBLES: Record<string, number> = {
  colH: 1024, colXt: 1024, colP: 1024, GA: 2048, GB: 2048, GT: 2048, pen: 2048, xst: 16, roots: 32,
  mAct: 1024, mXt: 1024, mSt: 16, mRoot: 16, mHalf: 64, mSlope: 64, mCost: 64, mKern: 256, mBlur: 4,
};
const INTS: Record<string, number> = { sIdx: 16, codes: 32, outIdx: 16, mTaps: 4 };

export interface Core {
  run: (n: number, P: number, D: number, G: number, macs: number, hf: number, slope: number, over: number) => number;
  misfit: (n: number, P: number, cutters: number, blurs: number, cap: number, unit: number) => number;
  mem: WebAssembly.Memory; ptr: Record<string, number>; outG: () => number;
}
let core: Core | null | undefined;
let useWasm = true;
/** For tests: run the TypeScript instead of WebAssembly. */
export function setWasm(on: boolean): void { useWasm = on; }
export function wasmActive(): boolean { return getCore() !== null; }

export function getCore(): Core | null {
  if (!useWasm) return null;
  if (core !== undefined) return core;
  try {
    const bytes = Uint8Array.from(atob(DPCORE_WASM), (ch) => ch.charCodeAt(0));
    const ex = new WebAssembly.Instance(new WebAssembly.Module(bytes), {}).exports as any;
    const ptr: Record<string, number> = {};
    for (const k of [...Object.keys(DOUBLES), ...Object.keys(INTS)]) ptr[k] = ex[`p_${k}`]();
    core = { run: ex.dp_core, misfit: ex.misfit, mem: ex.memory, ptr, outG: ex.get_outG };
  } catch {
    core = null;
  }
  return core;
}

// Views of the core's arrays, remade when its memory grows (the old buffer is detached).
interface Views { buf: ArrayBuffer; f: Record<string, Float64Array>; i: Record<string, Int32Array> }
let views: Views | null = null;
export function coreViews(c: Core): Views {
  if (views && views.buf === c.mem.buffer) return views;
  const buf = c.mem.buffer, f: Record<string, Float64Array> = {}, i: Record<string, Int32Array> = {};
  for (const k in DOUBLES) f[k] = new Float64Array(buf, c.ptr[k], DOUBLES[k]);
  for (const k in INTS) i[k] = new Int32Array(buf, c.ptr[k], INTS[k]);
  views = { buf, f, i };
  return views;
}
