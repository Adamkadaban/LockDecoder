// Decodes one family per request, so the client can fit families in parallel. Requests with
// `coarseOnly` return the family's best coarse error (used to pick the families refined fully);
// `quick` refines from a single coarse start.
import { decode, type Decode } from './decode';
import type { DpResult } from './dp';

export type DecodeReply = { id: number; decodes: Decode[] } | { id: number; error: string };

// Coarse searches of the current photo (token), reused by its later requests for the same family.
let cacheToken: unknown = null;
const coarseStore = new Map<string, DpResult[]>();

self.onmessage = (e: MessageEvent) => {
  const { id, top, bot, family, pxPerBh, quick, coarseOnly, farOffset, stamp, token } = e.data;
  try {
    if (token !== cacheToken) {
      coarseStore.clear();
      cacheToken = token;
    }
    postMessage({ id, decodes: decode(top, bot, family, true, pxPerBh, { quick, coarseOnly, farOffset, stamp, coarseStore: token == null ? undefined : coarseStore }) } satisfies DecodeReply);
  } catch (err) {
    postMessage({ id, error: err instanceof Error ? err.message : String(err) } satisfies DecodeReply);
  }
};
