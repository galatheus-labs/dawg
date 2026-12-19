'use strict';
// Logo reads only the class logits at the end of each prompt. Keep the full
// verified model in FP16 and expand only the token rows that Logo uses.
async function createLogoCPU({ wasm, tuned, meta, fields }) {
  const original = resolveModelConfig(meta, tuned.byteLength);
  const targets = [...new Set(fields.ids.flat())];
  const input = targets.length;
  const cfg = { ...original, vocab: input + 1, max_seq: 75 };
  const d = cfg.token_values;
  if (cfg.arch !== 'gpt2' || !d || cfg.max_seq > original.max_seq)
    throw Error('This model does not support Logo on CPU.');
  const { e } = await configureWasm(wasm, cfg);
  const packed = new Uint16Array(tuned);
  const rest = original.vocab * d;
  if (!e.prompt_buffer || packed.length - rest + cfg.vocab * d !== e.weight_count())
    throw Error('Incompatible Logo weights. Reload the page.');
  const fp = halfTable();
  const weights = new Float32Array(e.memory.buffer, e.weights(), e.weight_count());
  const residual = new Float32Array(e.memory.buffer, e.prompt_buffer(), cfg.max_seq * cfg.width);
  const scores = new Float32Array(e.memory.buffer, e.output(), cfg.vocab);

  function token(id, slot) {
    if (!Number.isInteger(id) || id < 0 || id >= original.vocab) throw Error('Invalid token.');
    for (let j = 0; j < d; j++) weights[slot * d + j] = fp[packed[id * d + j]];
  }
  targets.forEach(token);
  return {
    bytes: e.memory.buffer.byteLength,
    predict(prompts) {
      postMessage({ layer: 0, layers: cfg.layers });
      // prepare() evolves the codes in-place. Restore the original parameters
      // at the start of each scene so a previous drawing cannot influence it.
      for (let i = rest, j = cfg.vocab * d; i < packed.length; i++) weights[j++] = fp[packed[i]];
      const states = prompts.map((ids) => {
        if (!ids.length || ids.length > cfg.max_seq) throw Error('Invalid drawing prompt.');
        ids.forEach((id, pos) => {
          token(id, input);
          if (!e.start_prompt(input, pos)) throw Error('Invalid drawing token.');
        });
        return residual.slice(0, ids.length * cfg.width);
      });
      const results = [];
      for (let layer = 0; layer < cfg.layers; layer++) {
        e.prepare(layer, 1);
        // Each prompt starts at position zero and overwrites its own causal KV
        // prefix. Only the residual stream needs to survive between layers.
        for (const state of states) {
          residual.set(state);
          e.prefill(layer, state.length / cfg.width);
          if (layer + 1 < cfg.layers) state.set(residual.subarray(0, state.length));
          else {
            e.project();
            const logits = new Float32Array(original.vocab).fill(NaN);
            targets.forEach((id, slot) => (logits[id] = scores[slot]));
            results.push(logits);
          }
        }
        postMessage({ layer: layer + 1, layers: cfg.layers });
      }
      return results;
    },
    destroy() {},
  };
}
