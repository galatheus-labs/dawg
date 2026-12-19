'use strict';
// A prompt is data. Tool arguments can only be selected from these fixed classes.
importScripts('core.js?prompt1', 'gpu.js');
let assets, model, mode;
const hex = async (data) =>
  Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', data)), (x) =>
    x.toString(16).padStart(2, '0'),
  ).join('');
const fetchFile = async (name, binary = false) => {
  const r = await fetch(name);
  if (!r.ok) throw Error('Could not load ' + name + '. Please try again.');
  return binary ? r.arrayBuffer() : r.json();
};
async function weights(url, size, progress) {
  const response = await fetch(url, { credentials: 'omit', referrerPolicy: 'no-referrer' });
  if (!response.ok) throw Error('Could not download the model. Please try again.');
  const reader = response.body.getReader();
  const output = new Uint8Array(size);
  let offset = 0;
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    if (offset + value.length > size) throw Error('Unexpected weight data. Please reload.');
    output.set(value, offset);
    offset += value.length;
    progress(value.length);
  }
  if (offset !== size) throw Error('Incomplete download. Please try again.');
  return output.buffer;
}
async function load(folder = '', promptOnly = false) {
  const [meta, patch, fields, vocab, wasm] = await Promise.all([
    fetchFile('model.json'),
    fetchFile(folder + 'patch.json'),
    fetchFile(folder + 'fields.json'),
    fetchFile('vocab.json'),
    fetchFile(promptOnly ? folder + 'prompt.wasm' : 'engine.wasm', true),
  ]);
  if (patch.parent !== meta.sha256) throw Error('Incompatible model. Please reload.');
  const patchSize = patch.offsets.reduce((n, [, size]) => n + size, 0);
  const total = meta.bytes + patchSize;
  let downloading = true,
    loaded = 0,
    last = -1;
  const progress = (chunk) => {
    if (!downloading) return;
    loaded += chunk;
    const percent = Math.floor((100 * loaded) / total);
    if (percent !== last) postMessage({ download: percent, loaded, total });
    last = percent;
  };
  progress(0);
  const [buf, bytes] = await Promise.all([
    weights(meta.url || 'model.f16', meta.bytes, progress),
    weights(patch.url || 'canvas.f16', patchSize, progress),
  ]).finally(() => {
    downloading = false;
  });
  if (patch.parent !== meta.sha256 || (await hex(buf)) !== meta.sha256 || (await hex(bytes)) !== patch.sha256)
    throw Error('The local files failed verification.');
  // The Logo classifier never switches back to the unpatched language model.
  const tuned = promptOnly ? buf : buf.slice(0);
  let src = 0;
  for (const [off, n] of patch.offsets) {
    new Uint8Array(tuned, off, n).set(new Uint8Array(bytes, src, n));
    src += n;
  }
  if (src !== bytes.byteLength || (await hex(tuned)) !== patch.fused) throw Error('Invalid drawing weights.');
  return { meta, buf: promptOnly ? null : buf, tuned, fields, wasm, tok: tokenizer(vocab) };
}
async function setup(type, folder) {
  if (!assets) assets = await load(folder);
  if (type === mode && model) return;
  const { buf, tuned, meta, wasm } = assets;
  const w = type === 'canvas' ? tuned : buf;
  if (model) model.destroy();
  model = null;
  if (!self.location.search.includes('cpu')) {
    try {
      model = await createWebGPUEngine(w, meta);
    } catch (_) {
      model = null;
    }
  }
  let backend = 'WebGPU';
  if (!model) {
    backend = 'WASM';
    const { e } = await engine(wasm, w, meta);
    let ready = false;
    model = {
      prefill(ids) {
        ids.forEach((id, pos) => {
          if (!e.start_prompt(id, pos)) throw Error('Invalid prompt.');
        });
        for (let layer = 0; layer < e.num_layers(); layer++) {
          if (!ready) e.prepare(layer, 1);
          e.prefill(layer, ids.length);
        }
        ready = true;
      },
      step(id, pos) {
        if (!e.step(id, pos)) throw Error('Invalid token.');
      },
      logits() {
        e.project();
        return new Float32Array(e.memory.buffer, e.output(), meta.config.vocab);
      },
      destroy() {},
    };
  }
  mode = type;
  postMessage({ backend, mode });
}
function classify(logits) {
  const { ids, values } = assets.fields;
  const result = {},
    probs = [];
  Object.keys(values).forEach((name, i) => {
    const scores = ids[i].map((t) => logits[t]);
    if (!scores.every(Number.isFinite)) throw Error('The drawing engine returned an invalid score.');
    const best = Math.max(...scores);
    probs.push(1 / scores.reduce((x, y) => x + Math.exp(y - best), 0));
    result[name] = values[name][scores.indexOf(best)];
  });
  return { result, probs };
}
async function canvas(text) {
  const { tok, fields } = assets;
  const ids = tok.encode(fields.prefix + text + fields.suffix);
  if (!ids.length || ids.length > 80) throw Error('Use a shorter drawing instruction.');
  await model.prefill(ids);
  return classify(model.logits());
}
// Rank the same clue after every candidate noun. Including the noun's own
// probability would reward frequent words even when they fit the clue poorly.
async function guess(text, id) {
  const { tok, fields } = assets;
  const tail = tok.encode(' ' + text + '.');
  if (tail.length < 2 || tail.length > 20) throw Error('Try a shorter clue.');
  const scores = [];
  for (const motif of fields.values.motif) {
    const start = tok.encode('The ' + motif);
    await model.prefill(start);
    let logp = 0;
    for (let j = 0; j < tail.length; j++) {
      const logits = model.logits();
      let max = -Infinity,
        total = 0;
      for (const x of logits) if (x > max) max = x;
      for (const x of logits) total += Math.exp(x - max);
      logp += logits[tail[j]] - max - Math.log(total);
      if (j + 1 < tail.length) await model.step(tail[j], start.length + j);
    }
    if (!Number.isFinite(logp)) throw Error('Could not score that clue.');
    scores.push({ motif, logp });
    postMessage({ id, progress: scores.length, total: fields.values.motif.length });
  }
  return scores.sort((a, b) => b.logp - a.logp);
}
async function completion(text) {
  const ids = assets.tok.encode(text);
  if (!ids.length || ids.length > 210) throw Error('Try a shorter sentence.');
  await model.prefill(ids);
  const out = [];
  for (let j = 0; j < 32; j++) {
    const scores = model.logits();
    let next = 0;
    for (let i = 1; i < scores.length; i++) if (scores[i] > scores[next]) next = i;
    if (next === 50256) break;
    out.push(next);
    if (/[.!?\n]$/.test(assets.tok.decode(out))) break;
    await model.step(next, ids.length + j);
  }
  return assets.tok.decode(out);
}
let queue = Promise.resolve();
self.onmessage = ({ data: { id, type, text } }) => {
  queue = queue
    .then(async () => {
      await setup(['text', 'base', 'guess'].includes(type) ? 'base' : 'canvas');
      let response;
      if (type === 'text') response = await completion(text);
      else if (type === 'guess') response = await guess(text, id);
      else if (type === 'init') response = true;
      else response = await canvas(text);
      postMessage({ id, response });
    })
    .catch((err) => postMessage({ id, error: err.message }));
};
