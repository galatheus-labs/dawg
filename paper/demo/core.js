// Shared DAWG worker core: dynamic model config resolution, parameterized WASM SIMD
// engine loader, multi-worker tile pipeline, BPE tokenizer, and KlongPy sampler.
let N = 50257,
  D = 512,
  MAX = 256;

function resolveModelConfig(info, byteLength) {
  const c = info?.config || {};
  const arch = c.arch || 'gpt2';
  const layers = c.layers ?? 24;
  const width = c.width ?? 1024;
  const heads = c.heads ?? 16;
  const kv_heads = c.kv_heads ?? heads;
  const head_dim = c.head_dim ?? width / heads;
  const ffn = c.ffn ?? (arch === 'llama' ? Math.ceil((8 * width) / 3 / 64) * 64 : 4 * width);
  const rank = c.rank ?? 16;
  return {
    arch,
    vocab: c.vocab ?? 50257,
    context: c.context ?? (arch === 'llama' ? 2048 : 1024),
    max_seq: c.max_seq ?? 256,
    layers,
    width,
    heads,
    kv_heads,
    head_dim,
    ffn,
    tile: c.tile ?? 64,
    latent: c.latent ?? 4,
    banks: c.banks ?? 8,
    rank,
    qkv_rank: c.qkv_rank ?? rank,
    attn_rank: c.attn_rank ?? rank,
    mlp_rank: c.mlp_rank ?? rank,
    lora_alpha: c.lora_alpha ?? 0,
    predictor_hidden: c.predictor_hidden ?? 256,
    local_mlp_hidden: c.local_mlp_hidden ?? 32,
    token_values: c.token_values ?? 512,
    position_values: c.position_values ?? (arch === 'gpt2' ? 128 : 0),
    tie_embeddings: c.tie_embeddings ?? true,
    rope_base: c.rope_base ?? 10000.0,
    norm_eps: c.norm_eps ?? (arch === 'llama' ? 1e-6 : 1e-5),
    cache_dtype: c.cache_dtype ?? 'auto',
    expected_bytes: info?.bytes ?? byteLength,
  };
}

function erf(x) {
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const p =
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return (x < 0 ? -1 : 1) * (1 - p * Math.exp(-x * x));
}

function wasmImports() {
  return {
    env: {
      erff: erf,
      expf: Math.exp,
      tanhf: Math.tanh,
      cosf: Math.cos,
      sinf: Math.sin,
      powf: Math.pow,
    },
  };
}

async function configureWasm(wasm, cfg) {
  N = cfg.vocab;
  D = cfg.token_values;
  MAX = cfg.max_seq;
  const { instance, module } = await WebAssembly.instantiate(wasm, wasmImports());
  const e = instance.exports;
  const ci = new Int32Array(e.memory.buffer, e.config_ints(), 21);
  ci[0] = cfg.arch === 'llama' ? 1 : 0;
  ci[1] = cfg.vocab;
  ci[2] = cfg.context;
  ci[3] = cfg.max_seq;
  ci[4] = cfg.layers;
  ci[5] = cfg.width;
  ci[6] = cfg.heads;
  ci[7] = cfg.kv_heads;
  ci[8] = cfg.head_dim;
  ci[9] = cfg.ffn;
  ci[10] = cfg.tile;
  ci[11] = cfg.latent;
  ci[12] = cfg.banks;
  ci[13] = cfg.qkv_rank;
  ci[14] = cfg.attn_rank;
  ci[15] = cfg.mlp_rank;
  ci[16] = cfg.predictor_hidden;
  ci[17] = cfg.local_mlp_hidden;
  ci[18] = cfg.token_values;
  ci[19] = cfg.position_values;
  ci[20] = cfg.tie_embeddings ? 1 : 0;
  const cf = new Float32Array(e.memory.buffer, e.config_floats(), 3);
  cf[0] = cfg.lora_alpha;
  cf[1] = cfg.rope_base;
  cf[2] = cfg.norm_eps;

  if (!e.init()) throw Error('Could not allocate memory for the local model.');
  return { e, module };
}

function halfTable() {
  const table = new Float32Array(65536);
  for (let i = 0; i < 65536; i++) {
    const exp = (i >> 10) & 31,
      frac = i & 1023;
    table[i] =
      (i >= 32768 ? -1 : 1) * (exp ? (1 + frac / 1024) * 2 ** (exp - 15) : frac * 2 ** -24);
  }
  return table;
}

async function engine(wasm, packed, info = null) {
  const cfg = resolveModelConfig(info, packed.byteLength);
  const { e, module } = await configureWasm(wasm, cfg);
  if (packed.byteLength !== e.weight_count() * 2) throw Error('Incompatible model layout.');
  const table = halfTable();
  const src = new Uint16Array(packed);
  const dst = new Float32Array(e.memory.buffer, e.weights(), src.length);
  for (let i = 0; i < src.length; i++) dst[i] = table[src[i]];
  return { e, module, cfg };
}

// Each producer owns an independent stripe of tile codes and advances it in
// depth order. Transfer outputs to the inference worker without shared memory.
function produce({ data: { module, packet, count } }) {
  const w = new WebAssembly.Instance(module, {
    env: {
      erff: erf,
      expf: Math.exp,
      tanhf: Math.tanh,
      cosf: Math.cos,
      sinf: Math.sin,
      powf: Math.pow,
    },
  }).exports;
  const mbox = w.alloc_mailbox(packet.length);
  if (!mbox) throw Error('Out of WASM memory in tile worker');
  new Float32Array(w.memory.buffer, mbox, packet.length).set(packet);
  const outLen = w.init_lane(count);
  const totalLayers = w.num_layers();
  for (let layer = 0; layer < totalLayers; layer++) {
    w.prepare(layer, count);
    const values = new Float32Array(w.memory.buffer, w.lane_output(), outLen).slice();
    postMessage({ layer, values }, [values.buffer]);
  }
  close();
}

async function parallelLayers(e, module, count, consume) {
  const totalLayers = e.num_layers();
  const source = erf.toString() + '\nonmessage = ' + produce.toString();
  const url = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }));
  const pool = [];
  const received = new Uint8Array(totalLayers);
  let timeout;
  try {
    await new Promise((resolve, reject) => {
      // Some browsers silently cap nested workers. Fall back if a lane stalls.
      const watch = () => {
        clearTimeout(timeout);
        timeout = setTimeout(() => reject(Error('Tile worker stalled')), 15000);
      };
      watch();
      for (let lane = 0; lane < count; lane++) {
        const worker = new Worker(url);
        pool.push(worker);
        worker.onerror = (event) => {
          event.preventDefault();
          reject(Error(event.message || 'Tile worker failed'));
        };
        worker.onmessageerror = () => reject(Error('Tile transfer failed'));
        worker.onmessage = ({ data: { layer, values } }) => {
          try {
            new Float32Array(e.memory.buffer, e.mailbox(), values.length).set(values);
            e.accept_lane(layer, lane, count);
            // Messages from each lane are FIFO, so layers complete in order.
            if (++received[layer] === count) {
              watch();
              consume(layer);
              if (layer === totalLayers - 1) resolve();
            }
          } catch (err) {
            reject(err);
          }
        };
        const packet = new Float32Array(
          e.memory.buffer,
          e.mailbox(),
          e.pack_lane(lane, count),
        ).slice();
        worker.postMessage({ module, packet, count }, [packet.buffer]);
      }
    });
  } finally {
    clearTimeout(timeout);
    pool.forEach((worker) => worker.terminate());
    URL.revokeObjectURL(url);
  }
}

// GPT-2 / byte-level BPE encoding. Map byte strings directly to their merge ranks.
function tokenizer(base64) {
  const pieces = base64.map((s) => atob(s));
  const V = pieces.length;
  const ranks = new Map(pieces.map((s, i) => [s, i]));
  ranks.delete(pieces[V - 1]);
  const utf8 = new TextEncoder();
  const split = /'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s/gu;
  function encode(text) {
    const ids = [];
    for (const [word] of text.matchAll(split)) {
      const bytes = Array.from(utf8.encode(word), (b) => String.fromCharCode(b));
      while (bytes.length > 1) {
        let best = V,
          at = -1;
        for (let i = 0; i < bytes.length - 1; i++) {
          const rank = ranks.get(bytes[i] + bytes[i + 1]);
          if (rank < best) {
            best = rank;
            at = i;
          }
        }
        if (at < 0) break;
        bytes.splice(at, 2, bytes[at] + bytes[at + 1]);
      }
      for (const b of bytes) ids.push(ranks.get(b));
    }
    return ids;
  }
  function decode(ids, stream = false) {
    const raw = ids.map((i) => pieces[i]).join('');
    return new TextDecoder().decode(
      Uint8Array.from(raw, (s) => s.charCodeAt(0)),
      { stream },
    );
  }
  return { encode, decode };
}

async function sampler(wasm) {
  const { instance } = await WebAssembly.instantiate(wasm, {
    env: {
      host_now_ms: () => Date.now(),
      host_perf_us: () => performance.now() * 1000,
    },
  });
  const k = instance.exports;
  k.kg_init(0, 8 * 1024 * 1024);
  function run(program) {
    const bytes = new TextEncoder().encode(program),
      ptr = k.kg_alloc(bytes.length);
    new Uint8Array(k.memory.buffer, ptr, bytes.length).set(bytes);
    const result = k.kg_eval(ptr, bytes.length);
    k.kg_free(ptr, bytes.length);
    const value = new TextDecoder().decode(
      new Uint8Array(k.memory.buffer, k.kg_result_ptr(), k.kg_result_len()),
    );
    if (result) throw Error('Klong sampler failed: ' + value);
    return value;
  }
  // Klong evaluates the softmax and samples its cumulative distribution.
  // Only bounded numeric values enter this expression. Prompt text never does.
  run(String.raw`pick::{p::2.718281828459045^(x%y);+/((+\p)<z*+/p)}`);
  return (scores, temp, draw = Math.random()) => {
    if (temp === 0) return 0;
    const scaled = scores.map((x) => (x - scores[0]).toFixed(7)).join(' ');
    const pick = Number(
      run('pick([' + scaled + '];' + temp.toFixed(3) + ';' + draw.toFixed(12) + ')'),
    );
    if (!Number.isInteger(pick) || pick < 0 || pick >= scores.length)
      throw Error('Invalid sampled index');
    return pick;
  };
}

function bestTokens(logits, k = 40) {
  const ids = [];
  let floor = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (!Number.isFinite(logits[i])) throw Error('Invalid prediction. Try restarting in CPU mode.');
    if (logits[i] <= floor) continue;
    let j = ids.length;
    while (j > 0 && logits[ids[j - 1]] < logits[i]) j--;
    ids.splice(j, 0, i);
    if (ids.length >= k) {
      ids.length = k;
      floor = logits[ids[k - 1]];
    }
  }
  let sum = 0;
  for (const l of logits) sum += Math.exp(l - logits[ids[0]]);
  return {
    ids,
    values: ids.map((i) => logits[i]),
    probs: ids.slice(0, 5).map((i) => Math.exp(logits[i] - logits[ids[0]]) / sum),
  };
}
