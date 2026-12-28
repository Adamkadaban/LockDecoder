// Matches one key type per request, so the client can spread types over several workers. `rough` requests
// return only the type's coarse errors, by which the client picks the types to read in full.
import { type Edges, type Reading, Store, coarseErrors, familyById, readLayouts } from './decode';
import type { StampCandidate } from './stamp';

/** `layouts`: whether to read the type in the edge as traced and in the ruler's view. */
export type DecodeRequest = { id: number; token: unknown; edges: Edges; family: string; rough?: boolean; layouts?: boolean[]; stamps?: StampCandidate[] };
export type DecodeReply = { id: number; errors: [number, number | null] } | { id: number; readings: (Reading | null)[] } | { id: number; error: string };

// Searches of the current photo (token), reused by its later requests for the same type.
let current: unknown = null, store = new Store();

self.onmessage = (e: MessageEvent<DecodeRequest>) => {
  const { id, token, edges, family, rough, layouts = [], stamps } = e.data;
  try {
    if (token !== current) {
      store = new Store();
      current = token;
    }
    const f = familyById(family)!;
    postMessage((rough ? { id, errors: coarseErrors(f, edges, store) }
      : { id, readings: readLayouts(f, edges, layouts, stamps, store) }) satisfies DecodeReply);
  } catch (err) {
    postMessage({ id, error: err instanceof Error ? err.message : String(err) } satisfies DecodeReply);
  }
};
