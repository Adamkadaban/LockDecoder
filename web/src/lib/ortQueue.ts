// ONNX Runtime Web is not reentrant: a call into its WASM module saves and restores the module's stack
// around awaits (on WebGPU it suspends while the GPU works), so a second call made before the first
// returns corrupts it. The run then fails ("Failed to download data from buffer") or the worker dies
// with "memory access out of bounds" (microsoft/onnxruntime#19443). The stamp reader loads and warms up
// while a photo may already be reading, so every session create and run goes through this queue and
// only one is in flight at a time.
import * as ort from 'onnxruntime-web/webgpu';

let queue: Promise<unknown> = Promise.resolve();

function exclusive<T>(f: () => Promise<T>): Promise<T> {
  const p = queue.then(f);
  queue = p.then(() => postMessage({ type: 'step' }), () => {}); // a sign of life for the page (client.ts)
  return p;
}

export function createSession(model: Uint8Array, opts: ort.InferenceSession.SessionOptions): Promise<ort.InferenceSession> {
  return exclusive(() => ort.InferenceSession.create(model, opts));
}

export function runSession(session: ort.InferenceSession, feeds: ort.InferenceSession.FeedsType): Promise<ort.InferenceSession.ReturnType> {
  return exclusive(() => session.run(feeds));
}
