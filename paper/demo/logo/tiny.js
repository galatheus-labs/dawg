'use strict';
// Two causal DAWG blocks, width 64, 4 heads. All model arithmetic runs in
// this worker. Generate the two small blocks once and reuse them for each subject.
function tinyLogo(info, buffer) {
  if (info.format !== 'dawg-logo-f16' || buffer.byteLength !== 487704)
    throw Error('Incompatible Tiny DAWG weights.');
  const fp = halfTable();
  const packed = new Uint16Array(buffer);
  const w = Object.create(null);
  let offset = 0;
  for (const [key, length] of Object.entries(info.sizes)) {
    w[key] = Float32Array.from(packed.subarray(offset, offset + length), (i) => fp[i]);
    offset += length;
  }
  if (offset !== packed.length) throw Error('Invalid Tiny DAWG layout.');
  const vocab = new Map(info.vocab.map((word, i) => [word, i + 2]));
  function encode(text) {
    const ids = [1];
    for (const word of text.toLowerCase().trim().split(/\s+/)) {
      if (vocab.has(word)) ids.push(vocab.get(word));
    }
    if (ids.length > 16) throw Error('Use a shorter description for each subject.');
    return ids;
  }

  function linear(x, matrix, bias) {
    const y = new Float32Array(matrix.length / x.length);
    let k = 0;
    for (let i = 0; i < y.length; i++) {
      let sum = bias ? bias[i] : 0;
      for (let j = 0; j < x.length; j++) sum += matrix[k++] * x[j];
      y[i] = sum;
    }
    return y;
  }
  function add(a, b) {
    for (let i = 0; i < a.length; i++) a[i] += b[i];
    return a;
  }
  function gelu(x) {
    return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
  }
  // The local tile MLP uses the normal CDF. Approximate erf to within 2e-7.
  function localGelu(x) {
    const t = 1 / (1 + (0.3275911 * Math.abs(x)) / Math.SQRT2);
    const a = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return x * 0.5 * (1 + Math.sign(x) * (1 - a * Math.exp(-0.5 * x * x)));
  }
  function block(layer) {
    const params = {};
    for (const [family, [shape, scale, shift]] of Object.entries(info.families)) {
      const [rows, cols = 1] = shape;
      const value = new Float32Array(rows * cols);
      const get = (key) => w[family + '.' + key];
      const seed = get('seed');
      const banks = get('decoder_banks');
      const recurrent = get('transition.0.weight');
      for (let i = 0; i < value.length / 64; i++) {
        const at = i * 8 + (recurrent ? 0 : (layer * seed.length) / 2);
        const z = seed.slice(at, at + 8);
        if (layer && recurrent) {
          const hidden = linear([...z, 1], recurrent, get('transition.0.bias')).map(gelu);
          add(z, linear(hidden, get('transition.2.weight'), get('transition.2.bias')));
        }
        let decoder = get('decoder.weight');
        if (banks) {
          const h = linear(z, get('local_mlp.project.weight')).map(localGelu);
          add(z, linear(h, get('local_mlp.out.weight')));
          const strips = cols / 64;
          const bank = (Math.floor(i / strips) + (i % strips)) % 8;
          decoder = banks.subarray(bank * 512, (bank + 1) * 512);
        }
        value.set(linear(z, decoder), i * 64);
      }
      if (banks) {
        const u = get('low_rank_u'),
          v = get('low_rank_v');
        for (let i = 0; i < rows; i++) {
          for (let j = 0; j < cols; j++) {
            let delta = 0;
            for (let r = 0; r < 4; r++)
              delta += u[(layer * rows + i) * 4 + r] * v[(layer * cols + j) * 4 + r];
            value[i * cols + j] += delta;
          }
        }
      }
      params[family] = value.map((x) => x * scale + shift);
    }
    return params;
  }
  const blocks = [block(0), block(1)];
  function norm(x, gain, bias) {
    let mean = 0,
      variance = 0;
    for (const a of x) mean += a;
    mean /= x.length;
    for (const a of x) variance += (a - mean) ** 2;
    const inv = 1 / Math.sqrt(variance / x.length + 1e-5);
    return x.map((a, i) => (a - mean) * inv * gain[i] + bias[i]);
  }
  function softmax(scores) {
    const top = Math.max(...scores);
    const exps = scores.map((s) => Math.exp(s - top));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((a) => a / sum);
  }
  function attend(qkv, i) {
    const out = new Float32Array(64);
    for (let h = 0; h < 64; h += 16) {
      const scores = [];
      for (let j = 0; j <= i; j++) {
        let dot = 0;
        for (let k = h; k < h + 16; k++) dot += qkv[i][k] * qkv[j][64 + k];
        scores.push(dot / 4);
      }
      const weights = softmax(scores);
      for (let k = h; k < h + 16; k++) {
        for (let j = 0; j <= i; j++) out[k] += weights[j] * qkv[j][128 + k];
      }
    }
    return out;
  }
  function classify(ids) {
    let x = ids.map((id, i) =>
      add(
        w['body.tokens.weight'].slice(64 * id, 64 * id + 64),
        w['body.positions.weight'].subarray(64 * i, 64 * i + 64),
      ),
    );
    for (const p of blocks) {
      const qkv = x.map((a) => linear(norm(a, p.ln1_w, p.ln1_b), p.qkv_w, p.qkv_b));
      x = x.map((a, i) => {
        add(a, linear(attend(qkv, i), p.attn_w, p.attn_b));
        const hidden = linear(norm(a, p.ln2_w, p.ln2_b), p.up_w, p.up_b).map(gelu);
        return add(a, linear(hidden, p.down_w, p.down_b));
      });
    }
    x = x.map((a) => norm(a, w['body.final_norm.weight'], w['body.final_norm.bias']));
    const gates = x.map((a) => linear(a, w['gates.weight']));
    // Pool the tokens independently for procedure, color, count and size.
    return [0, 1, 2, 3].map((field) => {
      const weights = softmax(gates.map((a, i) => a[field] + (field === 0 ? 0.8 * i : 0)));
      const pooled = new Float32Array(64);
      for (let i = 0; i < x.length; i++) for (let j = 0; j < 64; j++) pooled[j] += weights[i] * x[i][j];
      const key = 'heads.' + field;
      return linear(norm(pooled, w['norm.weight'], w['norm.bias']), w[key + '.weight'], w[key + '.bias']);
    });
  }
  return { encode, predict: (prompts) => prompts.map(classify) };
}
