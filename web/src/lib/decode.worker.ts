// Matches one key type per request, so the client can spread types over several workers. `rough` requests
// return only the type's coarse error, by which the client picks the types to read in full.
import { type Decode, type Edges, type Store, coarseError, decodeType, familyById } from './decode';
import type { StampCandidate } from './stamp';

export type DecodeRequest = { id: number; token: unknown; edges: Edges; family: string; rough?: boolean; stamps?: StampCandidate[] };
export type DecodeReply = { id: number; err: number } | { id: number; decode: Decode | null } | { id: number; error: string };

// Coarse searches of the current photo (token), reused by its later requests for the same type.
let current: unknown = null;
const store: Store = new Map();

self.onmessage = (e: MessageEvent<DecodeRequest>) => {
  const { id, token, edges, family, rough, stamps } = e.data;
  try {
    if (token !== current) {
      store.clear();
      current = token;
    }
    const f = familyById(family)!;
    postMessage((rough ? { id, err: coarseError(f, edges, store) } : { id, decode: decodeType(f, edges, stamps, store) }) satisfies DecodeReply);
  } catch (err) {
    postMessage({ id, error: err instanceof Error ? err.message : String(err) } satisfies DecodeReply);
  }
};
