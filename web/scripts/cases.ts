// Photos exported by train/export_parity.py, as the browser decoder takes them.
import type { Edges } from '../src/lib/decode';

const curve = (a: (number | null)[]) => Float64Array.from(a, (v) => (v === null ? NaN : v));
const ruled = (r: number[][] | null) => r && { x: Float64Array.from(r[0]), y: Float64Array.from(r[1]) };

/** What the decoder is given of an exported photo. */
export function edgesOf(c: any): Edges {
  return {
    top: curve(c.top), bot: curve(c.bot), pxPerBh: c.px_per_bh, farOffset: c.far_offset, looks: c.looks,
    tail: c.tail && { top: curve(c.tail[0]), bot: curve(c.tail[1]), ruler: ruled(c.tail_ruler) }, ruler: ruled(c.ruler),
    front: c.front, blur: c.blur ?? undefined,
  };
}
