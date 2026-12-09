/* Cutting Room: the listening worker.
   Hears the speech in a stretch of sound and sends back each word with the time it was said.
   It runs a small speech model (Whisper tiny, English) on this device, so the sound never leaves the phone.

   What it downloads, once, and the browser then keeps:
     - the Transformers.js library, from the jsDelivr copy of its npm release. It is only run if it matches the
       fingerprint below, so nobody can swap in different code.
     - the speech model, from huggingface.co, at one fixed revision.
   The runtime (ort-wasm-simd-threaded.mjs and .wasm) sits in this folder.

   Library: @huggingface/transformers 4.3.2 (Apache-2.0)
   Runtime: onnxruntime-web 1.31.0-dev.20260914-8d85527a0 (MIT)

   Messages in:  {type:'load'}                      get everything ready
                 {type:'run', id, audio}            audio is a Float32Array, one channel, 16000 samples a second, 30 s at most
   Messages out: {type:'load', pct}                 download progress, 0 to 100
                 {type:'ready'}
                 {type:'done', id, words:[{w,s,e}], text}    s and e are seconds from the start of that audio
                 {type:'error', id, stage:'load'|'run', message} */
const here = new URL('./', self.location.href).href;
const LIB = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js';
const LIB_SHA384 = 'xFDNfwR3J/vPYzGjMr1VSM8LHIcA+ii2Ha4x+6WAuISKpT9I0dxgF/mVQW+I0kSd';   /* of the file in the npm release */
const MODEL = 'onnx-community/whisper-tiny.en_timestamped';
const REVISION = 'aeaa13760958b03fac5062f457d317d3319c3168';   /* pinned, so the model cannot change under us */

let asr = null, loading = null;

async function library() {
  const r = await fetch(LIB);
  if (!r.ok) throw new Error('library answered ' + r.status);
  const buf = await r.arrayBuffer();
  const sum = new Uint8Array(await crypto.subtle.digest('SHA-384', buf));
  let b = '';
  for (let i = 0; i < sum.length; i++) b += String.fromCharCode(sum[i]);
  if (btoa(b) !== LIB_SHA384) throw new Error('library does not match its fingerprint');
  const url = URL.createObjectURL(new Blob([buf], { type: 'text/javascript' }));
  try { return await import(url); } finally { URL.revokeObjectURL(url); }
}

function load() {
  if (loading) return loading;
  const seen = {};
  let totals = false;
  loading = library().then((lib) => {
    const env = lib.env;
    env.allowLocalModels = false;
    env.useWasmCache = false;   /* take the runtime straight from this folder */
    env.backends.onnx.wasm.wasmPaths = { mjs: here + 'ort-wasm-simd-threaded.mjs', wasm: here + 'ort-wasm-simd-threaded.wasm' };
    env.backends.onnx.wasm.numThreads = 1;
    return lib.pipeline('automatic-speech-recognition', MODEL, {
      revision: REVISION,
      dtype: 'q8',
      device: 'wasm',
      progress_callback: (p) => {
        if (!p) return;
        if (p.status === 'progress_total' && isFinite(p.progress)) {
          totals = true;
          postMessage({ type: 'load', pct: Math.max(0, Math.min(100, Math.round(p.progress))) });
        } else if (!totals && p.status === 'progress' && p.file && p.total) {
          seen[p.file] = [p.loaded || 0, p.total];
          let a = 0, c = 0;
          for (const k in seen) { a += seen[k][0]; c += seen[k][1]; }
          postMessage({ type: 'load', pct: Math.min(99, Math.round(a / Math.max(c, 4.2e7) * 100)) });
        }
      },
    });
  }).then((p) => { asr = p; postMessage({ type: 'ready' }); return p; });
  loading.catch(() => { loading = null; });
  return loading;
}

self.onmessage = async (ev) => {
  const m = ev.data || {};
  if (m.type === 'load') {
    try { await load(); } catch (err) { postMessage({ type: 'error', id: m.id, stage: 'load', message: String((err && err.message) || err) }); }
    return;
  }
  if (m.type !== 'run') return;
  let stage = 'load';
  try {
    const hear = await load();
    stage = 'run';
    const out = await hear(m.audio, { return_timestamps: 'word', max_new_tokens: 224 });
    const words = [];
    for (const c of (out && out.chunks) || []) {
      const ts = c.timestamp || [];
      words.push({ w: String(c.text || ''), s: typeof ts[0] === 'number' ? ts[0] : null, e: typeof ts[1] === 'number' ? ts[1] : null });
    }
    postMessage({ type: 'done', id: m.id, words, text: String((out && out.text) || '') });
  } catch (err) {
    postMessage({ type: 'error', id: m.id, stage, message: String((err && err.message) || err) });
  }
};
