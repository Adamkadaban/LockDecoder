// Photos exported by train/export_parity.py, as the browser decoder takes them.
import type { Edges } from '../src/lib/decode';

const curve = (a: (number | null)[]) => Float64Array.from(a, (v) => (v === null ? NaN : v));

/** What the decoder is given of an exported photo. */
export function edgesOf(c: any): Edges {
  return {
    top: curve(c.top), bot: curve(c.bot), pxPerBh: c.px_per_bh, farOffset: c.far_offset, head: c.head, grooves: c.grooves,
    tail: c.tail && { top: curve(c.tail[0]), bot: curve(c.tail[1]) }, ruler: c.ruler && { x: Float64Array.from(c.ruler[0]), y: Float64Array.from(c.ruler[1]) },
    front: c.front, blur: c.blur ?? undefined,
  };
}
