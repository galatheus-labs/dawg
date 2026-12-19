// Full WebGPU WGSL runtime for DAWG: GPU tile transitions + bank-projected latent
// GEMV/GEMM + factored LoRA + two-stage embeddings. Completely shape-parameterized from
// `model.json` (no hardcoded model dimensions, latent caps, head_dim caps, or max_seq caps).

const resolveConfigGPU =
  typeof resolveModelConfig === 'function'
    ? resolveModelConfig
    : function (info, byteLength) {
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
      };

function buildFamilySpecs(cfg) {
  const W = cfg.width,
    L = cfg.layers,
    resScale = 0.02 / Math.sqrt(2 * L);
  if (cfg.arch === 'llama') {
    const qW = cfg.heads * cfg.head_dim;
    const kvW = cfg.kv_heads * cfg.head_dim;
    return [
      { name: 'attn_norm', rows: W, cols: 1, scale: 0.02, offset: 1.0, rank: 0 },
      { name: 'q_proj', rows: qW, cols: W, scale: 0.02, offset: 0.0, rank: cfg.attn_rank },
      { name: 'k_proj', rows: kvW, cols: W, scale: 0.02, offset: 0.0, rank: cfg.attn_rank },
      { name: 'v_proj', rows: kvW, cols: W, scale: 0.02, offset: 0.0, rank: cfg.attn_rank },
      { name: 'o_proj', rows: W, cols: qW, scale: resScale, offset: 0.0, rank: cfg.attn_rank },
      { name: 'ffn_norm', rows: W, cols: 1, scale: 0.02, offset: 1.0, rank: 0 },
      { name: 'gate_proj', rows: cfg.ffn, cols: W, scale: 0.02, offset: 0.0, rank: cfg.mlp_rank },
      { name: 'up_proj', rows: cfg.ffn, cols: W, scale: 0.02, offset: 0.0, rank: cfg.mlp_rank },
      { name: 'down_proj', rows: W, cols: cfg.ffn, scale: resScale, offset: 0.0, rank: cfg.mlp_rank },
    ];
  }
  return [
    { name: 'ln1_w', rows: W, cols: 1, scale: 0.02, offset: 1.0, rank: 0 },
    { name: 'ln1_b', rows: W, cols: 1, scale: 0.02, offset: 0.0, rank: 0 },
    { name: 'qkv_w', rows: 3 * W, cols: W, scale: 0.02, offset: 0.0, rank: cfg.qkv_rank },
    { name: 'qkv_b', rows: 3 * W, cols: 1, scale: 0.02, offset: 0.0, rank: 0 },
    { name: 'attn_w', rows: W, cols: W, scale: resScale, offset: 0.0, rank: cfg.attn_rank },
    { name: 'attn_b', rows: W, cols: 1, scale: 0.02, offset: 0.0, rank: 0 },
    { name: 'ln2_w', rows: W, cols: 1, scale: 0.02, offset: 1.0, rank: 0 },
    { name: 'ln2_b', rows: W, cols: 1, scale: 0.02, offset: 0.0, rank: 0 },
    { name: 'up_w', rows: cfg.ffn, cols: W, scale: 0.02, offset: 0.0, rank: cfg.mlp_rank },
    { name: 'up_b', rows: cfg.ffn, cols: 1, scale: 0.02, offset: 0.0, rank: 0 },
    { name: 'down_w', rows: W, cols: cfg.ffn, scale: resScale, offset: 0.0, rank: cfg.mlp_rank },
    { name: 'down_b', rows: W, cols: 1, scale: 0.02, offset: 0.0, rank: 0 },
  ];
}

const DAWG_WGSL_COMMON = `
fn f16_get(word: u32, lane: u32) -> f32 {
  return unpack2x16float(word)[lane];
}
fn fast_erf(x: f32) -> f32 {
  let ax = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * ax);
  let p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  let y = 1.0 - p * exp(-min(ax * ax, 80.0));
  return select(-y, y, x >= 0.0);
}
fn gelu_exact(v: f32) -> f32 {
  return v * 0.5 * (1.0 + fast_erf(v * 0.70710678118));
}
fn gelu_tanh(z: f32) -> f32 {
  let y = clamp(0.7978845608 * z * (1.0 + 0.044715 * z * z), -5.0, 5.0);
  let t = y * y;
  let a = y * (135135.0 + t * (17325.0 + t * (378.0 + t)));
  let b = 135135.0 + t * (62370.0 + t * (3150.0 + t * 28.0));
  return 0.5 * z * (1.0 + a / b);
}
`;

function makePrepareShader(cacheF16, latentDim) {
  const zCap = Math.max(1, latentDim);
  const outType = cacheF16 ? 'u32' : 'f32';
  const write2D = cacheF16
    ? `
    let out_base = (params.local_layer * params.blocks + tile_id) * (d >> 1u);
    for (var k = 0u; k < d; k += 2u) {
      out_buf[out_base + (k >> 1u)] = pack2x16float(vec2<f32>(zt[k], zt[k + 1u]));
    }`
    : `
    let out_base = (params.local_layer * params.blocks + tile_id) * d;
    for (var k = 0u; k < d; k++) {
      out_buf[out_base + k] = zt[k];
    }`;
  return (
    DAWG_WGSL_COMMON +
    `
struct PrepParams {
  blocks: u32,
  d: u32,
  H: u32,
  mlp_h: u32,
  layer: u32,
  local_layer: u32,
  is_matrix: u32,
  rows: u32,
  grid_x: u32,
  seed_off: u32,
  bank_off: u32,
  mi_off: u32,
  mo_off: u32,
  a_off: u32,
  b_off: u32,
  c_off: u32,
  d_off: u32,
  depth_key: f32,
  scale: f32,
  offset: f32,
  sh_base_u32: u32,
  sh_words: u32,
}
@group(0) @binding(0) var<uniform> params: PrepParams;
@group(0) @binding(1) var<storage, read> w_f16: array<u32>;
@group(0) @binding(2) var<storage, read_write> state_z: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<${outType}>;

var<workgroup> sh_w: array<u32, 3072>;

fn w16_global(idx: u32) -> f32 {
  return unpack2x16float(w_f16[idx >> 1u])[idx & 1u];
}

fn w16_param(idx: u32) -> f32 {
  if (params.sh_words > 0u) {
    let w_idx = (idx >> 1u) - params.sh_base_u32;
    return unpack2x16float(sh_w[w_idx])[idx & 1u];
  }
  return unpack2x16float(w_f16[idx >> 1u])[idx & 1u];
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  for (var w = lid; w < params.sh_words; w += 64u) {
    sh_w[w] = w_f16[params.sh_base_u32 + w];
  }
  if (params.sh_words > 0u) {
    workgroupBarrier();
  }
  let tile_id = (wg.y * params.grid_x + wg.x) * 64u + lid;
  if (tile_id >= params.blocks) { return; }
  let d = params.d;
  let H = params.H;
  var z: array<f32, ${zCap}>;
  if (params.layer == 0u) {
    let sb = params.seed_off + tile_id * d;
    for (var k = 0u; k < d; k++) { z[k] = w16_global(sb + k); }
  } else {
    let sb = tile_id * d;
    for (var k = 0u; k < d; k++) { z[k] = state_z[sb + k]; }
    var dz: array<f32, ${zCap}>;
    for (var k = 0u; k < d; k++) { dz[k] = 0.0; }
    let key_off = params.a_off + d * H;
    for (var i = 0u; i < H; i++) {
      var acc = w16_param(params.b_off + i) + w16_param(key_off + i) * params.depth_key;
      for (var k = 0u; k < d; k++) {
        acc += w16_param(params.a_off + k * H + i) * z[k];
      }
      let h = gelu_tanh(acc);
      for (var k = 0u; k < d; k++) {
        dz[k] += w16_param(params.c_off + k * H + i) * h;
      }
    }
    for (var k = 0u; k < d; k++) {
      z[k] += w16_param(params.d_off + k) + dz[k];
    }
  }
  let sb = tile_id * d;
  for (var k = 0u; k < d; k++) { state_z[sb + k] = z[k]; }

  if (params.is_matrix == 1u) {
    var zt: array<f32, ${zCap}>;
    for (var k = 0u; k < d; k++) { zt[k] = z[k]; }
    if (params.mlp_h > 0u) {
      for (var i = 0u; i < params.mlp_h; i++) {
        var v = 0.0;
        let mi_row = params.mi_off + i * d;
        for (var k = 0u; k < d; k++) { v += z[k] * w16_param(mi_row + k); }
        let s = gelu_exact(v);
        for (var k = 0u; k < d; k++) {
          zt[k] += s * w16_param(params.mo_off + k * params.mlp_h + i);
        }
      }
    }
    ${write2D}
  }
}
`
  );
}

const PREPARE_1D_DECODE_WGSL = `
struct Vec1DParams {
  rows: u32,
  d: u32,
  layer: u32,
  bank_off: u32,
  vec1d_off: u32,
  pad0: u32,
  scale: f32,
  offset: f32,
}
@group(0) @binding(0) var<uniform> params: Vec1DParams;
@group(0) @binding(1) var<storage, read> w_f16: array<u32>;
@group(0) @binding(2) var<storage, read> state_z: array<f32>;
@group(0) @binding(3) var<storage, read_write> vec1d: array<f32>;

fn w16(idx: u32) -> f32 {
  return unpack2x16float(w_f16[idx >> 1u])[idx & 1u];
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  if (j >= params.rows) { return; }
  let tile_id = j >> 6u;
  let elem = j & 63u;
  var acc = 0.0;
  let b_row = params.bank_off + elem * params.d;
  let z_row = tile_id * params.d;
  for (var k = 0u; k < params.d; k++) {
    acc += w16(b_row + k) * state_z[z_row + k];
  }
  vec1d[params.vec1d_off + params.layer * params.rows + j] = params.offset + params.scale * acc;
}
`;

function makeEmbedShader(posCapDim) {
  const pCap = Math.max(1, posCapDim);
  return (
    DAWG_WGSL_COMMON +
    `
struct EmbedParams {
  T: u32,
  W: u32,
  D_tok: u32,
  pos_offset: u32,
  pos_values: u32,
  pos_banks: u32,
  pos_mlp_h: u32,
  grid_x: u32,
  pos_bank_off: u32,
  pos_mi_off: u32,
  pos_mo_off: u32,
  tile_len: u32,
}
@group(0) @binding(0) var<uniform> params: EmbedParams;
@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read> tok_codes: array<u32>;
@group(0) @binding(3) var<storage, read> tok_proj: array<u32>;
@group(0) @binding(4) var<storage, read> pos_f16: array<u32>;
@group(0) @binding(5) var<storage, read_write> x_out: array<f32>;

var<workgroup> part: array<f32, 64>;
var<workgroup> pos_m: array<f32, ${pCap}>;

fn p16(idx: u32) -> f32 {
  return unpack2x16float(pos_f16[idx >> 1u])[idx & 1u];
}

@compute @workgroup_size(64)
fn embed_tok(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let job = wg.y * params.grid_x + wg.x;
  let total = params.T * params.W;
  if (job >= total) { return; }
  let t = job / params.W;
  let i = job - t * params.W;
  let tok_id = ids[t];
  if (params.D_tok == 0u) {
    if (lid == 0u) {
      let idx = tok_id * params.W + i;
      x_out[job] = unpack2x16float(tok_codes[idx >> 1u])[idx & 1u];
    }
    return;
  }
  let half_d = params.D_tok >> 1u;
  let c_base = tok_id * half_d;
  let p_base = i * half_d;
  var acc = 0.0;
  for (var k = lid; k < half_d; k += 64u) {
    acc += dot(unpack2x16float(tok_codes[c_base + k]), unpack2x16float(tok_proj[p_base + k]));
  }
  part[lid] = acc;
  for (var s = 32u; s > 0u; s >>= 1u) {
    workgroupBarrier();
    if (lid < s) { part[lid] += part[lid + s]; }
  }
  if (lid == 0u) { x_out[job] = part[0]; }
}

@compute @workgroup_size(64)
fn embed_pos(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let tiles_per_row = params.W / params.tile_len;
  let job = wg.y * params.grid_x + wg.x;
  if (job >= params.T * tiles_per_row) { return; }
  let t = job / tiles_per_row;
  let tile_t = job - t * tiles_per_row;
  let pos = params.pos_offset + t;
  let d_pos = params.pos_values / tiles_per_row;
  if (lid == 0u) {
    var z: array<f32, ${pCap}>;
    var m: array<f32, ${pCap}>;
    let c_off = pos * params.pos_values + tile_t * d_pos;
    for (var k = 0u; k < d_pos; k++) {
      z[k] = p16(c_off + k) / 0.02;
      m[k] = z[k];
    }
    for (var i = 0u; i < params.pos_mlp_h; i++) {
      var v = 0.0;
      for (var k = 0u; k < d_pos; k++) { v += z[k] * p16(params.pos_mi_off + i * d_pos + k); }
      let s = gelu_exact(v);
      for (var k = 0u; k < d_pos; k++) {
        m[k] += s * p16(params.pos_mo_off + k * params.pos_mlp_h + i);
      }
    }
    for (var k = 0u; k < d_pos; k++) { pos_m[k] = m[k]; }
  }
  workgroupBarrier();
  let bank_id = (pos + tile_t) % params.pos_banks;
  for (var elem = lid; elem < params.tile_len; elem += 64u) {
    let b_off = params.pos_bank_off + (bank_id * params.tile_len + elem) * d_pos;
    var acc = 0.0;
    for (var k = 0u; k < d_pos; k++) { acc += p16(b_off + k) * pos_m[k]; }
    x_out[t * params.W + tile_t * params.tile_len + elem] += 0.02 * acc;
  }
}
`
  );
}

const NORM_WGSL = `
struct NormParams {
  T: u32,
  W: u32,
  w_off: u32,
  b_off: u32,
  is_rms: u32,
  has_bias: u32,
  eps: f32,
  pad0: u32,
}
@group(0) @binding(0) var<uniform> params: NormParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> wb: array<f32>;
@group(0) @binding(3) var<storage, read_write> n_out: array<f32>;

var<workgroup> sh: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let t = wg.x;
  if (t >= params.T) { return; }
  let W = params.W;
  let base = t * W;
  var mean = 0.0;
  if (params.is_rms == 0u) {
    var s = 0.0;
    for (var j = lid; j < W; j += 256u) { s += x_in[base + j]; }
    sh[lid] = s;
    for (var st = 128u; st > 0u; st >>= 1u) {
      workgroupBarrier();
      if (lid < st) { sh[lid] += sh[lid + st]; }
    }
    workgroupBarrier();
    mean = sh[0] / f32(W);
  }
  var sq = 0.0;
  for (var j = lid; j < W; j += 256u) {
    let d = x_in[base + j] - mean;
    sq += d * d;
  }
  sh[lid] = sq;
  for (var st = 128u; st > 0u; st >>= 1u) {
    workgroupBarrier();
    if (lid < st) { sh[lid] += sh[lid + st]; }
  }
  workgroupBarrier();
  let inv = inverseSqrt(sh[0] / f32(W) + params.eps);
  for (var j = lid; j < W; j += 256u) {
    let w = wb[params.w_off + j];
    let b = select(0.0, wb[params.b_off + j], params.has_bias == 1u);
    n_out[base + j] = (x_in[base + j] - mean) * inv * w + b;
  }
}
`;

const LINEAR_PREP_WGSL = `
struct BankProjParams {
  T: u32,
  cols: u32,
  strips: u32,
  d: u32,
  banks: u32,
  bank_off: u32,
  grid_x: u32,
  pad0: u32,
}
@group(0) @binding(0) var<uniform> params: BankProjParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> w_f16: array<u32>;
@group(0) @binding(3) var<storage, read_write> tmp_banks: array<f32>;

var<workgroup> x_tile: array<f32, 64>;

fn w16(idx: u32) -> f32 {
  return unpack2x16float(w_f16[idx >> 1u])[idx & 1u];
}

@compute @workgroup_size(64)
fn bank_proj(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let job = wg.y * params.grid_x + wg.x;
  if (job >= params.T * params.strips) { return; }
  let t = job / params.strips;
  let strip = job - t * params.strips;
  x_tile[lid] = src[t * params.cols + strip * 64u + lid];
  workgroupBarrier();

  let K = params.strips * params.d;
  let bd = params.banks * params.d;
  for (var idx = lid; idx < bd; idx += 64u) {
    let b = idx / params.d;
    let k = idx - b * params.d;
    let eff_b = (b + strip) % params.banks;
    let b_base = params.bank_off + eff_b * 64u * params.d + k;
    var acc = 0.0;
    for (var j = 0u; j < 64u; j++) {
      acc += x_tile[j] * w16(b_base + j * params.d);
    }
    tmp_banks[(t * params.banks + b) * K + strip * params.d + k] = acc;
  }
}
`;

const LORA_V_WGSL = `
struct LoraVParams {
  T: u32,
  cols: u32,
  rank: u32,
  local_layer: u32,
  grid_x: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}
@group(0) @binding(0) var<uniform> params: LoraVParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> v_f16: array<u32>;
@group(0) @binding(3) var<storage, read_write> low_out: array<f32>;

var<workgroup> part: array<f32, 256>;

fn v16(idx: u32) -> f32 {
  return unpack2x16float(v_f16[idx >> 1u])[idx & 1u];
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let job = wg.y * params.grid_x + wg.x;
  if (job >= params.T * params.rank) { return; }
  let t = job / params.rank;
  let p = job - t * params.rank;
  let v_layer = params.local_layer * params.cols * params.rank + p;
  let x_base = t * params.cols;
  var acc = 0.0;
  for (var j = lid; j < params.cols; j += 256u) {
    acc += src[x_base + j] * v16(v_layer + j * params.rank);
  }
  part[lid] = acc;
  for (var s = 128u; s > 0u; s >>= 1u) {
    workgroupBarrier();
    if (lid < s) { part[lid] += part[lid + s]; }
  }
  if (lid == 0u) { low_out[job] = part[0]; }
}
`;

function makeLinearRowsShader(cacheF16) {
  const zType = cacheF16 ? 'u32' : 'vec4<f32>';
  const readZVec4 = cacheF16
    ? `
      let zi = (z_row_k4 + k4) << 1u;
      let zv = vec4<f32>(unpack2x16float(z_tilde[zi]), unpack2x16float(z_tilde[zi + 1u]));`
    : `
      let zv = z_tilde[z_row_k4 + k4];`;
  return `
struct RowsParams {
  T: u32,
  rows: u32,
  K4: u32,
  banks: u32,
  rank: u32,
  z_local_layer: u32,
  u_local_layer: u32,
  bias_off: u32,
  has_bias: u32,
  residual: u32,
  grid_x: u32,
  scale: f32,
  lora_scale: f32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}
@group(0) @binding(0) var<uniform> params: RowsParams;
@group(0) @binding(1) var<storage, read> z_tilde: array<${zType}>;
@group(0) @binding(2) var<storage, read> tmp_banks: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> u_f16: array<u32>;
@group(0) @binding(4) var<storage, read> low_in: array<f32>;
@group(0) @binding(5) var<storage, read> bias_1d: array<f32>;
@group(0) @binding(6) var<storage, read_write> dst: array<f32>;

var<workgroup> row_acc: array<f32, 128>;

fn u16(idx: u32) -> f32 {
  return unpack2x16float(u_f16[idx >> 1u])[idx & 1u];
}

@compute @workgroup_size(32, 4)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let wg_id = wg.y * params.grid_x + wg.x;
  let row_groups = (params.rows + 3u) >> 2u;
  if (wg_id >= params.T * row_groups) { return; }
  let t = wg_id / row_groups;
  let r = (wg_id - t * row_groups) * 4u + lid.y;
  let lane = lid.x;
  let sh_base = lid.y * 32u;

  var acc = 0.0;
  if (r < params.rows) {
    let b = r % params.banks;
    let tmp_base = (t * params.banks + b) * params.K4;
    let z_row_k4 = (params.z_local_layer * params.rows + r) * params.K4;
    for (var k4 = lane; k4 < params.K4; k4 += 32u) {
      ${readZVec4}
      acc += dot(zv, tmp_banks[tmp_base + k4]);
    }
    if (params.rank > 0u) {
      let u_base = (params.u_local_layer * params.rows + r) * params.rank;
      let low_base = t * params.rank;
      var l_acc = 0.0;
      for (var p = lane; p < params.rank; p += 32u) {
        l_acc += u16(u_base + p) * low_in[low_base + p];
      }
      acc += params.lora_scale * l_acc;
    }
  }
  row_acc[sh_base + lane] = acc;
  for (var s = 16u; s > 0u; s >>= 1u) {
    workgroupBarrier();
    if (lane < s) { row_acc[sh_base + lane] += row_acc[sh_base + lane + s]; }
  }
  if (lane == 0u && r < params.rows) {
    var y = row_acc[sh_base] * params.scale;
    if (params.has_bias == 1u) { y += bias_1d[params.bias_off + r]; }
    let out_idx = t * params.rows + r;
    if (params.residual == 1u) {
      dst[out_idx] += y;
    } else {
      dst[out_idx] = y;
    }
  }
}
`;
}

const ATTN_WGSL = `
struct AttnParams {
  T: u32,
  heads: u32,
  kv_heads: u32,
  head_dim: u32,
  max_seq: u32,
  pos_offset: u32,
  layer: u32,
  is_fused_qkv: u32,
  use_rope: u32,
  rope_base: f32,
  inv_sqrt_hd: f32,
  grid_x: u32,
}
@group(0) @binding(0) var<uniform> params: AttnParams;
@group(0) @binding(1) var<storage, read> q_or_qkv: array<f32>;
@group(0) @binding(2) var<storage, read> k_in: array<f32>;
@group(0) @binding(3) var<storage, read> v_in: array<f32>;
@group(0) @binding(4) var<storage, read_write> q_rot: array<f32>;
@group(0) @binding(5) var<storage, read_write> kv_cache: array<f32>;

@compute @workgroup_size(64)
fn prep_qkv(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let qW = params.heads * params.head_dim;
  let kvW = params.kv_heads * params.head_dim;
  let half = params.head_dim >> 1u;
  let total_q_pairs = params.T * params.heads * half;
  let idx = (wg.y * params.grid_x + wg.x) * 64u + lid;
  if (idx < total_q_pairs) {
    let t = idx / (params.heads * half);
    let rem = idx - t * (params.heads * half);
    let h = rem / half;
    let pair = rem - h * half;
    let stride = select(qW, 3u * qW, params.is_fused_qkv == 1u);
    let q0_i = t * stride + h * params.head_dim + pair;
    var q0 = q_or_qkv[q0_i];
    var q1 = q_or_qkv[q0_i + half];
    if (params.use_rope == 1u) {
      let pos = f32(params.pos_offset + t);
      let freq = pos / pow(params.rope_base, f32(pair * 2u) / f32(params.head_dim));
      let c = cos(freq);
      let s = sin(freq);
      let nq0 = q0 * c - q1 * s;
      let nq1 = q1 * c + q0 * s;
      q0 = nq0;
      q1 = nq1;
    }
    let dst_i = t * qW + h * params.head_dim + pair;
    q_rot[dst_i] = q0;
    q_rot[dst_i + half] = q1;
  }

  let total_kv_pairs = params.T * params.kv_heads * half;
  if (idx < total_kv_pairs) {
    let t = idx / (params.kv_heads * half);
    let rem = idx - t * (params.kv_heads * half);
    let kh = rem / half;
    let pair = rem - kh * half;
    var k0: f32;
    var k1: f32;
    var v0: f32;
    var v1: f32;
    if (params.is_fused_qkv == 1u) {
      let base = t * 3u * qW;
      let ko = base + qW + kh * params.head_dim + pair;
      let vo = base + 2u * qW + kh * params.head_dim + pair;
      k0 = q_or_qkv[ko];
      k1 = q_or_qkv[ko + half];
      v0 = q_or_qkv[vo];
      v1 = q_or_qkv[vo + half];
    } else {
      let ko = t * kvW + kh * params.head_dim + pair;
      k0 = k_in[ko];
      k1 = k_in[ko + half];
      v0 = v_in[ko];
      v1 = v_in[ko + half];
    }
    if (params.use_rope == 1u) {
      let pos = f32(params.pos_offset + t);
      let freq = pos / pow(params.rope_base, f32(pair * 2u) / f32(params.head_dim));
      let c = cos(freq);
      let s = sin(freq);
      let nk0 = k0 * c - k1 * s;
      let nk1 = k1 * c + k0 * s;
      k0 = nk0;
      k1 = nk1;
    }
    let pos_idx = params.pos_offset + t;
    let cache_base = (params.layer * params.max_seq + pos_idx) * (2u * kvW);
    let co = cache_base + kh * params.head_dim + pair;
    kv_cache[co] = k0;
    kv_cache[co + half] = k1;
    kv_cache[co + kvW] = v0;
    kv_cache[co + kvW + half] = v1;
  }
}
`;

function makeAttnMixShader(headDim) {
  const hdCap = Math.max(2, headDim);
  const dPerThread = Math.max(1, Math.ceil(hdCap / 64));
  return `
struct AttnMixParams {
  T: u32,
  heads: u32,
  kv_heads: u32,
  head_dim: u32,
  max_seq: u32,
  pos_offset: u32,
  local_layer: u32,
  inv_sqrt_hd: f32,
  grid_x: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}
@group(0) @binding(0) var<uniform> params: AttnMixParams;
@group(0) @binding(1) var<storage, read> q_rot: array<f32>;
@group(0) @binding(2) var<storage, read> kv_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> att_out: array<f32>;

var<workgroup> q_sh: array<f32, ${hdCap}>;
var<workgroup> tile_s: array<f32, 64>;
var<workgroup> red: array<f32, 64>;
var<workgroup> ctrl: array<f32, 3>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let job = wg.y * params.grid_x + wg.x;
  if (job >= params.T * params.heads) { return; }
  let t = job / params.heads;
  let h = job - t * params.heads;
  let hd = params.head_dim;
  let qW = params.heads * hd;
  let kvW = params.kv_heads * hd;
  let kv_h = h / (params.heads / params.kv_heads);
  let pos = params.pos_offset + t;

  for (var d = lid; d < hd; d += 64u) {
    q_sh[d] = q_rot[t * qW + h * hd + d];
  }
  if (lid == 0u) {
    ctrl[1] = -1e30;
    ctrl[2] = 0.0;
  }
  workgroupBarrier();

  let layer_base = params.local_layer * params.max_seq * (2u * kvW);
  var acc_v: array<f32, ${dPerThread}>;
  for (var c = 0u; c < ${dPerThread}u; c++) { acc_v[c] = 0.0; }

  for (var j0 = 0u; j0 <= pos; j0 += 64u) {
    let j = j0 + lid;
    var s = -1e30;
    if (j <= pos) {
      let k_off = layer_base + j * (2u * kvW) + kv_h * hd;
      var dot_qk = 0.0;
      for (var d = 0u; d < hd; d++) {
        dot_qk += q_sh[d] * kv_cache[k_off + d];
      }
      s = dot_qk * params.inv_sqrt_hd;
    }
    red[lid] = s;
    for (var st = 32u; st > 0u; st >>= 1u) {
      workgroupBarrier();
      if (lid < st) { red[lid] = max(red[lid], red[lid + st]); }
    }
    workgroupBarrier();
    let tile_max = red[0];
    let old_max = ctrl[1];
    let new_max = max(old_max, tile_max);
    let w = select(0.0, exp(s - new_max), j <= pos);
    tile_s[lid] = w;
    red[lid] = w;
    for (var st = 32u; st > 0u; st >>= 1u) {
      workgroupBarrier();
      if (lid < st) { red[lid] += red[lid + st]; }
    }
    workgroupBarrier();
    let alpha = select(0.0, exp(old_max - new_max), old_max > -1e29);
    if (lid == 0u) {
      ctrl[0] = alpha;
      ctrl[1] = new_max;
      ctrl[2] = ctrl[2] * alpha + red[0];
    }
    workgroupBarrier();
    let a_scale = ctrl[0];
    let tk_end = min(64u, pos - j0 + 1u);
    for (var c = 0u; c < ${dPerThread}u; c++) {
      let d = c * 64u + lid;
      if (d < hd) {
        var v_sum = acc_v[c] * a_scale;
        for (var tk = 0u; tk < tk_end; tk++) {
          let v_off = layer_base + (j0 + tk) * (2u * kvW) + kvW + kv_h * hd + d;
          v_sum += tile_s[tk] * kv_cache[v_off];
        }
        acc_v[c] = v_sum;
      }
    }
    workgroupBarrier();
  }

  let inv_sum = 1.0 / ctrl[2];
  for (var c = 0u; c < ${dPerThread}u; c++) {
    let d = c * 64u + lid;
    if (d < hd) {
      att_out[t * qW + h * hd + d] = acc_v[c] * inv_sum;
    }
  }
}
`;
}

const FFN_ACT_WGSL =
  DAWG_WGSL_COMMON +
  `
struct ActParams {
  count: u32,
  mode: u32,
  grid_x: u32,
  pad0: u32,
}
@group(0) @binding(0) var<uniform> params: ActParams;
@group(0) @binding(1) var<storage, read> up_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> h_io: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let idx = (wg.y * params.grid_x + wg.x) * 256u + lid;
  if (idx >= params.count) { return; }
  let v = h_io[idx];
  if (params.mode == 0u) {
    h_io[idx] = gelu_tanh(v);
  } else {
    let sig = 1.0 / (1.0 + exp(-clamp(v, -80.0, 80.0)));
    h_io[idx] = (v * sig) * up_in[idx];
  }
}
`;

const HEAD_WGSL = `
struct HeadParams {
  W: u32,
  D_tok: u32,
  vocab: u32,
  last_tok_off: u32,
  grid_x: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}
@group(0) @binding(0) var<uniform> params: HeadParams;
@group(0) @binding(1) var<storage, read> vec_in: array<f32>;
@group(0) @binding(2) var<storage, read> mat_f16: array<u32>;
@group(0) @binding(3) var<storage, read_write> vec_out: array<f32>;

var<workgroup> part: array<f32, 64>;

fn m16(idx: u32) -> f32 {
  return unpack2x16float(mat_f16[idx >> 1u])[idx & 1u];
}

@compute @workgroup_size(64)
fn stage1_proj(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let d = wg.x;
  if (d >= params.D_tok) { return; }
  var acc = 0.0;
  for (var i = lid; i < params.W; i += 64u) {
    acc += vec_in[params.last_tok_off + i] * m16(i * params.D_tok + d);
  }
  part[lid] = acc;
  for (var s = 32u; s > 0u; s >>= 1u) {
    workgroupBarrier();
    if (lid < s) { part[lid] += part[lid + s]; }
  }
  if (lid == 0u) { vec_out[d] = part[0]; }
}

@compute @workgroup_size(64)
fn stage2_vocab(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let row = wg.y * params.grid_x + wg.x;
  if (row >= params.vocab) { return; }
  let inner = select(params.D_tok, params.W, params.D_tok == 0u);
  let in_off = select(0u, params.last_tok_off, params.D_tok == 0u);
  let half_in = inner >> 1u;
  let w_base = row * half_in;
  var acc = 0.0;
  for (var k = lid; k < half_in; k += 64u) {
    let pair = unpack2x16float(mat_f16[w_base + k]);
    let x0 = vec_in[in_off + (k << 1u)];
    let x1 = vec_in[in_off + (k << 1u) + 1u];
    acc += pair.x * x0 + pair.y * x1;
  }
  part[lid] = acc;
  for (var s = 32u; s > 0u; s >>= 1u) {
    workgroupBarrier();
    if (lid < s) { part[lid] += part[lid + s]; }
  }
  if (lid == 0u) { vec_out[row] = part[0]; }
}
`;

async function createWebGPUEngine(packedWeights, info) {
  if (!navigator.gpu) return null;
  const cfg = resolveConfigGPU(info, packedWeights.byteLength);
  if (
    cfg.latent < 1 ||
    (cfg.head_dim & 1) !== 0 ||
    cfg.width % cfg.tile !== 0 ||
    cfg.ffn % cfg.tile !== 0
  ) {
    return null;
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return null;

  const lim = adapter.limits;
  const device = await adapter.requestDevice({
    requiredLimits: {
      maxBufferSize: lim.maxBufferSize,
      maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
      maxComputeWorkgroupStorageSize: lim.maxComputeWorkgroupStorageSize,
    },
  });

  let lost = false;
  device.lost.then(() => {
    lost = true;
  });

  const families = buildFamilySpecs(cfg);
  const srcU16 = new Uint16Array(packedWeights);
  let cursor = 0;
  const takeRange = (elems) => {
    const start = cursor;
    cursor += elems;
    if (cursor > srcU16.length) {
      device.destroy();
      throw Error('Incompatible model layout.');
    }
    return { start, elems };
  };

  // Parse header slices (in uint16 elements) matching export.py byte-for-byte.
  const tokCodesSlice = takeRange(
    cfg.token_values > 0 ? cfg.vocab * cfg.token_values : cfg.vocab * cfg.width,
  );
  const tokProjSlice = cfg.token_values > 0 ? takeRange(cfg.width * cfg.token_values) : null;
  let lmHeadSlice = null;
  if (cfg.arch === 'llama' && !cfg.tie_embeddings) {
    lmHeadSlice = takeRange(cfg.vocab * cfg.width);
  }
  let posSlices = null;
  if (cfg.position_values > 0) {
    const dPos = cfg.position_values / (cfg.width / cfg.tile);
    const pCodes = takeRange(cfg.context * cfg.position_values);
    const pBanks = takeRange(cfg.banks * cfg.tile * dPos);
    const pMi = takeRange(cfg.local_mlp_hidden * dPos);
    const pMo = takeRange(dPos * cfg.local_mlp_hidden);
    posSlices = {
      start: pCodes.start,
      elems: pCodes.elems + pBanks.elems + pMi.elems + pMo.elems,
      bankOff: pBanks.start - pCodes.start,
      miOff: pMi.start - pCodes.start,
      moOff: pMo.start - pCodes.start,
    };
  }
  const finalNormWSlice = takeRange(cfg.width);
  const finalNormBSlice = cfg.arch === 'gpt2' ? takeRange(cfg.width) : null;

  let total2DCodes = 0;
  let vec1dTotalFloats = cfg.width * (cfg.arch === 'gpt2' ? 2 : 1); // reserve slot 0 for final_norm
  const famMeta = [];
  for (const spec of families) {
    const isMatrix = spec.cols > 1;
    if (isMatrix && (spec.cols % cfg.tile !== 0 || (spec.cols / cfg.tile) * cfg.latent < 4)) {
      device.destroy();
      return null;
    }
    const count = spec.rows * spec.cols;
    const blocks = Math.ceil(count / cfg.tile);
    const seed = takeRange(blocks * cfg.latent);
    const effBanks = isMatrix ? Math.min(cfg.banks, blocks) : 1;
    const bank = takeRange(effBanks * cfg.tile * cfg.latent);
    const u = isMatrix && spec.rank > 0 ? takeRange(cfg.layers * spec.rows * spec.rank) : null;
    const v = isMatrix && spec.rank > 0 ? takeRange(cfg.layers * spec.cols * spec.rank) : null;
    const mi =
      isMatrix && cfg.local_mlp_hidden > 0 ? takeRange(cfg.local_mlp_hidden * cfg.latent) : null;
    const mo =
      isMatrix && cfg.local_mlp_hidden > 0 ? takeRange(cfg.latent * cfg.local_mlp_hidden) : null;
    const a = takeRange(cfg.predictor_hidden * (cfg.latent + 1));
    const b = takeRange(cfg.predictor_hidden);
    const c = takeRange(cfg.latent * cfg.predictor_hidden);
    const d = takeRange(cfg.latent);
    if (isMatrix) total2DCodes += cfg.layers * blocks * cfg.latent;
    const vec1dOff = isMatrix ? 0 : vec1dTotalFloats;
    if (!isMatrix) vec1dTotalFloats += cfg.layers * spec.rows;
    famMeta.push({
      spec,
      isMatrix,
      blocks,
      effBanks,
      seed,
      bank,
      u,
      v,
      mi,
      mo,
      a,
      b,
      c,
      d,
      vec1dOff,
    });
  }
  if (cursor !== srcU16.length) {
    device.destroy();
    throw Error('Incompatible model layout.');
  }

  const cacheF16 =
    (cfg.latent & 1) === 0 &&
    (cfg.cache_dtype === 'f16' ||
      (cfg.cache_dtype === 'auto' && total2DCodes * 4 > 256 * 1024 * 1024));
  const maxBind = Math.floor(
    Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize) / 16,
  ) * 16;

  const usage = GPUBufferUsage;
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');

  const alloc = (bytes, flags) =>
    device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 4) * 4), usage: flags });

  const uploadF16Range = (start, elems) => {
    const byteLen = Math.ceil((elems * 2) / 4) * 4;
    const buf = device.createBuffer({
      size: Math.max(16, byteLen),
      usage: usage.STORAGE,
      mappedAtCreation: true,
    });
    new Uint16Array(buf.getMappedRange()).set(srcU16.subarray(start, start + elems));
    buf.unmap();
    return buf;
  };

  const uploadF16Segments = (segments) => {
    const totalElems = segments.reduce((acc, s) => acc + (s ? s.elems : 0), 0);
    const byteLen = Math.ceil((totalElems * 2) / 4) * 4;
    const buf = device.createBuffer({
      size: Math.max(16, byteLen),
      usage: usage.STORAGE,
      mappedAtCreation: true,
    });
    const dst = new Uint16Array(buf.getMappedRange());
    let off = 0;
    const offs = [];
    for (const seg of segments) {
      offs.push(off);
      if (seg) {
        dst.set(srcU16.subarray(seg.start, seg.start + seg.elems), off);
        off += seg.elems;
      }
    }
    buf.unmap();
    return { buf, offs };
  };

  if (tokCodesSlice.elems * 2 > maxBind) {
    await device.popErrorScope();
    await device.popErrorScope();
    device.destroy();
    return null;
  }

  const dummyBuf = alloc(16, usage.STORAGE);
  const tokCodesBuf = uploadF16Range(tokCodesSlice.start, tokCodesSlice.elems);
  const tokProjBuf = tokProjSlice
    ? uploadF16Range(tokProjSlice.start, tokProjSlice.elems)
    : dummyBuf;
  const lmHeadBuf = lmHeadSlice ? uploadF16Range(lmHeadSlice.start, lmHeadSlice.elems) : tokCodesBuf;
  const posBuf = posSlices ? uploadF16Range(posSlices.start, posSlices.elems) : dummyBuf;

  // Decode final_norm weights (and GPT-2 bias) to FP32 at offset 0 of vec1dBuf.
  const vec1dBuf = alloc(vec1dTotalFloats * 4, usage.STORAGE | usage.COPY_DST);
  const decodeF16ToF32 = (slice) => {
    const out = new Float32Array(slice.elems);
    for (let i = 0; i < slice.elems; i++) {
      const h = srcU16[slice.start + i];
      const exp = (h >> 10) & 31,
        frac = h & 1023;
      out[i] = (h >= 32768 ? -1 : 1) * (exp ? (1 + frac / 1024) * 2 ** (exp - 15) : frac * 2 ** -24);
    }
    return out;
  };
  device.queue.writeBuffer(vec1dBuf, 0, decodeF16ToF32(finalNormWSlice));
  if (finalNormBSlice) {
    device.queue.writeBuffer(vec1dBuf, cfg.width * 4, decodeF16ToF32(finalNormBSlice));
  }

  // Allocate per-family static weights, layer-chunked z_tilde caches, and layer-chunked U/V adapters.
  let maxBlocksD = 0;
  let maxCols = cfg.width;
  let maxRows = cfg.width;
  let maxRank = 0;
  const famGPU = [];
  for (const fm of famMeta) {
    const { buf: staticBuf, offs } = uploadF16Segments([
      fm.seed,
      fm.bank,
      fm.mi,
      fm.mo,
      fm.a,
      fm.b,
      fm.c,
      fm.d,
    ]);
    maxBlocksD = Math.max(maxBlocksD, fm.blocks * cfg.latent);
    if (!fm.isMatrix) {
      famGPU.push({ ...fm, staticBuf, offs });
      continue;
    }
    maxCols = Math.max(maxCols, fm.spec.cols);
    maxRows = Math.max(maxRows, fm.spec.rows);
    maxRank = Math.max(maxRank, fm.spec.rank);

    const bytesPerLayerZ = fm.blocks * cfg.latent * (cacheF16 ? 2 : 4);
    if (bytesPerLayerZ > maxBind) {
      await device.popErrorScope();
      await device.popErrorScope();
      device.destroy();
      return null;
    }
    const zLayersPerChunk = Math.max(1, Math.min(cfg.layers, Math.floor(maxBind / bytesPerLayerZ)));
    const zChunks = [];
    for (let l0 = 0; l0 < cfg.layers; l0 += zLayersPerChunk) {
      const cnt = Math.min(zLayersPerChunk, cfg.layers - l0);
      zChunks.push(alloc(cnt * bytesPerLayerZ, usage.STORAGE));
    }

    const chunkedUpload = (slice, elemsPerLayer) => {
      if (!slice) return { layersPerChunk: cfg.layers, chunks: [dummyBuf] };
      const bpl = elemsPerLayer * 2;
      const lpc = Math.max(1, Math.min(cfg.layers, Math.floor(maxBind / bpl)));
      const chunks = [];
      for (let l0 = 0; l0 < cfg.layers; l0 += lpc) {
        const cnt = Math.min(lpc, cfg.layers - l0);
        chunks.push(uploadF16Range(slice.start + l0 * elemsPerLayer, cnt * elemsPerLayer));
      }
      return { layersPerChunk: lpc, chunks };
    };
    const uPack = chunkedUpload(fm.u, fm.spec.rows * fm.spec.rank);
    const vPack = chunkedUpload(fm.v, fm.spec.cols * fm.spec.rank);

    famGPU.push({
      ...fm,
      staticBuf,
      offs,
      zLayersPerChunk,
      zChunks,
      uLayersPerChunk: uPack.layersPerChunk,
      uChunks: uPack.chunks,
      vLayersPerChunk: vPack.layersPerChunk,
      vChunks: vPack.chunks,
    });
  }

  // Runtime activation, state, and layer-chunked KV-cache buffers.
  const maxBatch = cfg.max_seq;
  const qW = cfg.heads * cfg.head_dim;
  const kvW = cfg.kv_heads * cfg.head_dim;
  const kvBytesPerLayer = cfg.max_seq * 2 * kvW * 4;
  if (kvBytesPerLayer > maxBind) {
    await device.popErrorScope();
    await device.popErrorScope();
    device.destroy();
    return null;
  }
  const kvLayersPerChunk = Math.max(1, Math.min(cfg.layers, Math.floor(maxBind / kvBytesPerLayer)));
  const kvChunks = [];
  for (let l0 = 0; l0 < cfg.layers; l0 += kvLayersPerChunk) {
    const cnt = Math.min(kvLayersPerChunk, cfg.layers - l0);
    kvChunks.push(alloc(cnt * kvBytesPerLayer, usage.STORAGE));
  }

  const stateZBuf = alloc(maxBlocksD * 4, usage.STORAGE);
  const idsBuf = alloc(maxBatch * 4, usage.STORAGE | usage.COPY_DST);
  const xBuf = alloc(maxBatch * cfg.width * 4, usage.STORAGE);
  const nBuf = alloc(maxBatch * cfg.width * 4, usage.STORAGE);
  const qkvOrQBuf = alloc(maxBatch * (cfg.arch === 'gpt2' ? 3 * cfg.width : qW) * 4, usage.STORAGE);
  const kBuf = cfg.arch === 'llama' ? alloc(maxBatch * kvW * 4, usage.STORAGE) : dummyBuf;
  const vBuf = cfg.arch === 'llama' ? alloc(maxBatch * kvW * 4, usage.STORAGE) : dummyBuf;
  const qRotBuf = alloc(maxBatch * qW * 4, usage.STORAGE);
  const attBuf = alloc(maxBatch * qW * 4, usage.STORAGE);
  const hBuf = alloc(maxBatch * cfg.ffn * 4, usage.STORAGE);
  const upBuf = cfg.arch === 'llama' ? alloc(maxBatch * cfg.ffn * 4, usage.STORAGE) : dummyBuf;
  const maxStripsD = (maxCols / cfg.tile) * cfg.latent;
  const tmpBanksBuf = alloc(maxBatch * cfg.banks * maxStripsD * 4, usage.STORAGE);
  const lowBuf = alloc(maxBatch * Math.max(1, maxRank) * 4, usage.STORAGE);
  const featBuf = alloc(Math.max(16, cfg.token_values * 4), usage.STORAGE);
  const scoresBuf = alloc(cfg.vocab * 4, usage.STORAGE | usage.COPY_SRC);
  const readbackBuf = alloc(cfg.vocab * 4, usage.COPY_DST | usage.MAP_READ);

  // Dynamic-offset uniform slab (sized dynamically for deep 32L-128L stacks).
  const UNI_STRIDE = 256;
  const MAX_OPS = Math.max(1024, cfg.layers * 36 + 64);
  const uniSlab = new ArrayBuffer(MAX_OPS * UNI_STRIDE);
  const uniU32 = new Uint32Array(uniSlab);
  const uniF32 = new Float32Array(uniSlab);
  const uniBuf = alloc(MAX_OPS * UNI_STRIDE, usage.UNIFORM | usage.COPY_DST);

  // Compile compute pipelines with explicit dynamic-uniform layout on binding 0.
  async function makePipe(code, entryPoint, numStorageRead, numStorageRW) {
    const entries = [
      {
        binding: 0,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type: 'uniform', hasDynamicOffset: true },
      },
    ];
    for (let i = 0; i < numStorageRead; i++) {
      entries.push({
        binding: 1 + i,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type: 'read-only-storage' },
      });
    }
    for (let i = 0; i < numStorageRW; i++) {
      entries.push({
        binding: 1 + numStorageRead + i,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type: 'storage' },
      });
    }
    const bgl = device.createBindGroupLayout({ entries });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
    const mod = device.createShaderModule({ code });
    const pipe = await device.createComputePipelineAsync({
      layout,
      compute: { module: mod, entryPoint },
    });
    return { pipe, bgl };
  }

  const dPos = cfg.position_values > 0 ? cfg.position_values / (cfg.width / cfg.tile) : 1;
  const embedShader = makeEmbedShader(dPos);
  const [
    pPrep,
    pPrep1D,
    pEmbedTok,
    pEmbedPos,
    pNorm,
    pBankProj,
    pLoraV,
    pLinRows,
    pAttnPrep,
    pAttnMix,
    pFfnAct,
    pHead1,
    pHead2,
  ] = await Promise.all([
    makePipe(makePrepareShader(cacheF16, cfg.latent), 'main', 1, 2),
    makePipe(PREPARE_1D_DECODE_WGSL, 'main', 2, 1),
    makePipe(embedShader, 'embed_tok', 4, 1),
    makePipe(embedShader, 'embed_pos', 4, 1),
    makePipe(NORM_WGSL, 'main', 2, 1),
    makePipe(LINEAR_PREP_WGSL, 'bank_proj', 2, 1),
    makePipe(LORA_V_WGSL, 'main', 2, 1),
    makePipe(makeLinearRowsShader(cacheF16), 'main', 5, 1),
    makePipe(ATTN_WGSL, 'prep_qkv', 3, 2),
    makePipe(makeAttnMixShader(cfg.head_dim), 'main', 2, 1),
    makePipe(FFN_ACT_WGSL, 'main', 1, 1),
    makePipe(HEAD_WGSL, 'stage1_proj', 2, 1),
    makePipe(HEAD_WGSL, 'stage2_vocab', 2, 1),
  ]);

  const valErr = await device.popErrorScope();
  const oomErr = await device.popErrorScope();
  if (valErr || oomErr) {
    device.destroy();
    return null;
  }

  const bind = (pObj, bufs) =>
    device.createBindGroup({
      layout: pObj.bgl,
      entries: [
        { binding: 0, resource: { buffer: uniBuf, size: UNI_STRIDE } },
        ...bufs.map((buffer, i) => ({ binding: i + 1, resource: { buffer } })),
      ],
    });

  // Pre-build reusable bind groups (including per-chunk KV cache groups).
  const bgEmbedTok = bind(pEmbedTok, [idsBuf, tokCodesBuf, tokProjBuf, posBuf, xBuf]);
  const bgEmbedPos = bind(pEmbedPos, [idsBuf, tokCodesBuf, tokProjBuf, posBuf, xBuf]);
  const bgNormX = bind(pNorm, [xBuf, vec1dBuf, nBuf]);
  const bgAttnPrepByChunk = kvChunks.map((kvb) =>
    bind(pAttnPrep, [qkvOrQBuf, kBuf, vBuf, qRotBuf, kvb]),
  );
  const bgAttnMixByChunk = kvChunks.map((kvb) => bind(pAttnMix, [qRotBuf, kvb, attBuf]));
  const bgFfnAct = bind(pFfnAct, [upBuf, hBuf]);
  const bgHead1 = bind(pHead1, [nBuf, tokProjBuf, featBuf]);
  const bgHead2 = bind(pHead2, [cfg.token_values > 0 ? featBuf : nBuf, lmHeadBuf, scoresBuf]);

  const byName = Object.fromEntries(famGPU.map((f) => [f.spec.name, f]));
  for (const f of famGPU) {
    if (!f.isMatrix) {
      f.bgPrep = bind(pPrep, [f.staticBuf, stateZBuf, dummyBuf]);
      f.bgPrep1D = bind(pPrep1D, [f.staticBuf, stateZBuf, vec1dBuf]);
    } else {
      f.bgPrepByChunk = f.zChunks.map((zb) => bind(pPrep, [f.staticBuf, stateZBuf, zb]));
    }
  }

  // Helper to pre-build per-layer linear bind groups for `(family, srcBuf, dstBuf, biasFamName)`.
  function makeLinearOp(famName, srcB, dstB, biasName) {
    const f = byName[famName];
    const biasFam = biasName ? byName[biasName] : null;
    const bgBank = bind(pBankProj, [srcB, f.staticBuf, tmpBanksBuf]);
    const bgVByLayer = [];
    const bgRowsByLayer = [];
    for (let l = 0; l < cfg.layers; l++) {
      const zChunk = f.zChunks[Math.floor(l / f.zLayersPerChunk)];
      const uChunk = f.uChunks[Math.floor(l / f.uLayersPerChunk)];
      const vChunk = f.vChunks[Math.floor(l / f.vLayersPerChunk)];
      bgVByLayer.push(f.spec.rank > 0 ? bind(pLoraV, [srcB, vChunk, lowBuf]) : null);
      bgRowsByLayer.push(bind(pLinRows, [zChunk, tmpBanksBuf, uChunk, lowBuf, vec1dBuf, dstB]));
    }
    return { f, biasFam, bgBank, bgVByLayer, bgRowsByLayer };
  }

  const linOps =
    cfg.arch === 'llama'
      ? {
          q: makeLinearOp('q_proj', nBuf, qkvOrQBuf, null),
          k: makeLinearOp('k_proj', nBuf, kBuf, null),
          v: makeLinearOp('v_proj', nBuf, vBuf, null),
          o: makeLinearOp('o_proj', attBuf, xBuf, null),
          gate: makeLinearOp('gate_proj', nBuf, hBuf, null),
          up: makeLinearOp('up_proj', nBuf, upBuf, null),
          down: makeLinearOp('down_proj', hBuf, xBuf, null),
        }
      : {
          qkv: makeLinearOp('qkv_w', nBuf, qkvOrQBuf, 'qkv_b'),
          attn: makeLinearOp('attn_w', attBuf, xBuf, 'attn_b'),
          up: makeLinearOp('up_w', nBuf, hBuf, 'up_b'),
          down: makeLinearOp('down_w', hBuf, xBuf, 'down_b'),
        };

  const grid2D = (total) => {
    const gx = Math.min(total, 32768);
    return [gx, Math.ceil(total / gx)];
  };

  let prepared = false;

  // Advance and cache all L layers of refined codes + 1D vectors on the GPU.
  async function prepareAll(onLayer) {
    if (prepared) return;
    // Process one family across all L layers per command submission so `stateZBuf`
    // is reused across families without allocating L-layer recurrent scratch, while
    // staying far below OS GPU watchdog timeouts even on 7B-13B shapes.
    const totalFams = famGPU.length;
    let reportedLayer = 0;
    for (let fi = 0; fi < totalFams; fi++) {
      const f = famGPU[fi];
      let op = 0;
      const cmd = device.createCommandEncoder();
      const pass = cmd.beginComputePass();
      const [gx, gy] = grid2D(Math.ceil(f.blocks / 64));
      // Shared-memory cache range covers [mi..d] (from f.offs[2] through end of f.d).
      const shStartElem = f.isMatrix && f.mi ? f.offs[2] : f.offs[4];
      const shEndElem = f.offs[7] + f.d.elems;
      const shBaseU32 = shStartElem >> 1;
      const shWords = Math.ceil(shEndElem / 2) - shBaseU32;
      const useShared = shWords <= 3072 ? shWords : 0;
      for (let l = 0; l < cfg.layers; l++) {
        const base = (op * UNI_STRIDE) >> 2;
        const localL = f.isMatrix ? l % f.zLayersPerChunk : 0;
        uniU32[base + 0] = f.blocks;
        uniU32[base + 1] = cfg.latent;
        uniU32[base + 2] = cfg.predictor_hidden;
        uniU32[base + 3] = f.isMatrix ? cfg.local_mlp_hidden : 0;
        uniU32[base + 4] = l;
        uniU32[base + 5] = localL;
        uniU32[base + 6] = f.isMatrix ? 1 : 0;
        uniU32[base + 7] = f.spec.rows;
        uniU32[base + 8] = gx;
        uniU32[base + 9] = f.offs[0];
        uniU32[base + 10] = f.offs[1];
        uniU32[base + 11] = f.offs[2];
        uniU32[base + 12] = f.offs[3];
        uniU32[base + 13] = f.offs[4];
        uniU32[base + 14] = f.offs[5];
        uniU32[base + 15] = f.offs[6];
        uniU32[base + 16] = f.offs[7];
        uniF32[base + 17] = cfg.layers > 1 ? l / (cfg.layers - 1) : 0;
        uniF32[base + 18] = f.spec.scale;
        uniF32[base + 19] = f.spec.offset;
        uniU32[base + 20] = shBaseU32;
        uniU32[base + 21] = useShared;

        pass.setPipeline(pPrep.pipe);
        pass.setBindGroup(
          0,
          f.isMatrix ? f.bgPrepByChunk[Math.floor(l / f.zLayersPerChunk)] : f.bgPrep,
          [op * UNI_STRIDE],
        );
        pass.dispatchWorkgroups(gx, gy);
        op++;

        if (!f.isMatrix) {
          const b1 = (op * UNI_STRIDE) >> 2;
          uniU32[b1 + 0] = f.spec.rows;
          uniU32[b1 + 1] = cfg.latent;
          uniU32[b1 + 2] = l;
          uniU32[b1 + 3] = f.offs[1];
          uniU32[b1 + 4] = f.vec1dOff;
          uniU32[b1 + 5] = 0;
          uniF32[b1 + 6] = f.spec.scale;
          uniF32[b1 + 7] = f.spec.offset;
          pass.setPipeline(pPrep1D.pipe);
          pass.setBindGroup(0, f.bgPrep1D, [op * UNI_STRIDE]);
          pass.dispatchWorkgroups(Math.ceil(f.spec.rows / 64));
          op++;
        }
      }
      pass.end();
      device.queue.writeBuffer(uniBuf, 0, uniSlab, 0, op * UNI_STRIDE);
      device.queue.submit([cmd.finish()]);

      const targetLayer = Math.floor(((fi + 1) * cfg.layers) / totalFams);
      while (reportedLayer < targetLayer) {
        reportedLayer++;
        if (onLayer) onLayer(reportedLayer);
      }
    }
    await device.queue.onSubmittedWorkDone();
    prepared = true;
  }

  function recordForward(pass, T, posOffset, opRef) {
    const nextOp = () => {
      const o = opRef.v++;
      return [o * UNI_STRIDE, (o * UNI_STRIDE) >> 2];
    };

    // 1. Token + optional tiled position embedding
    {
      const [off, b] = nextOp();
      const [gx, gy] = grid2D(T * cfg.width);
      uniU32[b + 0] = T;
      uniU32[b + 1] = cfg.width;
      uniU32[b + 2] = cfg.token_values;
      uniU32[b + 3] = posOffset;
      uniU32[b + 4] = cfg.position_values;
      uniU32[b + 5] = cfg.banks;
      uniU32[b + 6] = cfg.local_mlp_hidden;
      uniU32[b + 7] = gx;
      uniU32[b + 8] = posSlices ? posSlices.bankOff : 0;
      uniU32[b + 9] = posSlices ? posSlices.miOff : 0;
      uniU32[b + 10] = posSlices ? posSlices.moOff : 0;
      uniU32[b + 11] = cfg.tile;
      pass.setPipeline(pEmbedTok.pipe);
      pass.setBindGroup(0, bgEmbedTok, [off]);
      pass.dispatchWorkgroups(gx, gy);

      if (cfg.position_values > 0) {
        const [offP, bp] = nextOp();
        const tilesPerRow = cfg.width / cfg.tile;
        const [pgx, pgy] = grid2D(T * tilesPerRow);
        uniU32.set(uniU32.subarray(b, b + 12), bp);
        uniU32[bp + 7] = pgx;
        pass.setPipeline(pEmbedPos.pipe);
        pass.setBindGroup(0, bgEmbedPos, [offP]);
        pass.dispatchWorkgroups(pgx, pgy);
      }
    }

    const emitNorm = (wOff, bOff, hasBias) => {
      const [off, b] = nextOp();
      uniU32[b + 0] = T;
      uniU32[b + 1] = cfg.width;
      uniU32[b + 2] = wOff;
      uniU32[b + 3] = bOff;
      uniU32[b + 4] = cfg.arch === 'llama' ? 1 : 0;
      uniU32[b + 5] = hasBias ? 1 : 0;
      uniF32[b + 6] = cfg.norm_eps;
      pass.setPipeline(pNorm.pipe);
      pass.setBindGroup(0, bgNormX, [off]);
      pass.dispatchWorkgroups(T);
    };

    const emitLinear = (op, layer, residual, reuseBanks = false) => {
      const { f, biasFam } = op;
      const strips = f.spec.cols / cfg.tile;
      if (!reuseBanks) {
        const [offB, bb] = nextOp();
        const [bgx, bgy] = grid2D(T * strips);
        uniU32[bb + 0] = T;
        uniU32[bb + 1] = f.spec.cols;
        uniU32[bb + 2] = strips;
        uniU32[bb + 3] = cfg.latent;
        uniU32[bb + 4] = f.effBanks;
        uniU32[bb + 5] = f.offs[1];
        uniU32[bb + 6] = bgx;
        pass.setPipeline(pBankProj.pipe);
        pass.setBindGroup(0, op.bgBank, [offB]);
        pass.dispatchWorkgroups(bgx, bgy);
      }
      if (f.spec.rank > 0) {
        const [offV, bv] = nextOp();
        const [vgx, vgy] = grid2D(T * f.spec.rank);
        uniU32[bv + 0] = T;
        uniU32[bv + 1] = f.spec.cols;
        uniU32[bv + 2] = f.spec.rank;
        uniU32[bv + 3] = layer % f.vLayersPerChunk;
        uniU32[bv + 4] = vgx;
        pass.setPipeline(pLoraV.pipe);
        pass.setBindGroup(0, op.bgVByLayer[layer], [offV]);
        pass.dispatchWorkgroups(vgx, vgy);
      }
      {
        const [offR, br] = nextOp();
        const rowGroups = Math.ceil(f.spec.rows / 4);
        const [rgx, rgy] = grid2D(T * rowGroups);
        const loraScale =
          cfg.lora_alpha > 0 && f.spec.rank > 0 ? cfg.lora_alpha / f.spec.rank : 1.0;
        uniU32[br + 0] = T;
        uniU32[br + 1] = f.spec.rows;
        uniU32[br + 2] = (strips * cfg.latent) >> 2;
        uniU32[br + 3] = f.effBanks;
        uniU32[br + 4] = f.spec.rank;
        uniU32[br + 5] = layer % f.zLayersPerChunk;
        uniU32[br + 6] = layer % f.uLayersPerChunk;
        uniU32[br + 7] = biasFam ? biasFam.vec1dOff + layer * biasFam.spec.rows : 0;
        uniU32[br + 8] = biasFam ? 1 : 0;
        uniU32[br + 9] = residual ? 1 : 0;
        uniU32[br + 10] = rgx;
        uniF32[br + 11] = f.spec.scale;
        uniF32[br + 12] = loraScale;
        pass.setPipeline(pLinRows.pipe);
        pass.setBindGroup(0, op.bgRowsByLayer[layer], [offR]);
        pass.dispatchWorkgroups(rgx, rgy);
      }
    };

    const emitAttn = (layer) => {
      const kvChunkIdx = Math.floor(layer / kvLayersPerChunk);
      const kvLocalLayer = layer % kvLayersPerChunk;
      const half = cfg.head_dim >> 1;
      const totalPairs = T * Math.max(cfg.heads, cfg.kv_heads) * half;
      const [pgx, pgy] = grid2D(Math.ceil(totalPairs / 64));
      const [offP, bp] = nextOp();
      uniU32[bp + 0] = T;
      uniU32[bp + 1] = cfg.heads;
      uniU32[bp + 2] = cfg.kv_heads;
      uniU32[bp + 3] = cfg.head_dim;
      uniU32[bp + 4] = cfg.max_seq;
      uniU32[bp + 5] = posOffset;
      uniU32[bp + 6] = kvLocalLayer;
      uniU32[bp + 7] = cfg.arch === 'gpt2' ? 1 : 0;
      uniU32[bp + 8] = cfg.arch === 'llama' ? 1 : 0;
      uniF32[bp + 9] = cfg.rope_base;
      uniF32[bp + 10] = 1.0 / Math.sqrt(cfg.head_dim);
      uniU32[bp + 11] = pgx;
      pass.setPipeline(pAttnPrep.pipe);
      pass.setBindGroup(0, bgAttnPrepByChunk[kvChunkIdx], [offP]);
      pass.dispatchWorkgroups(pgx, pgy);

      const [mgx, mgy] = grid2D(T * cfg.heads);
      const [offM, bm] = nextOp();
      uniU32[bm + 0] = T;
      uniU32[bm + 1] = cfg.heads;
      uniU32[bm + 2] = cfg.kv_heads;
      uniU32[bm + 3] = cfg.head_dim;
      uniU32[bm + 4] = cfg.max_seq;
      uniU32[bm + 5] = posOffset;
      uniU32[bm + 6] = kvLocalLayer;
      uniF32[bm + 7] = 1.0 / Math.sqrt(cfg.head_dim);
      uniU32[bm + 8] = mgx;
      pass.setPipeline(pAttnMix.pipe);
      pass.setBindGroup(0, bgAttnMixByChunk[kvChunkIdx], [offM]);
      pass.dispatchWorkgroups(mgx, mgy);
    };

    // 2. Transformer layers 0 .. L - 1
    for (let l = 0; l < cfg.layers; l++) {
      if (cfg.arch === 'llama') {
        emitNorm(byName.attn_norm.vec1dOff + l * cfg.width, 0, false);
        emitLinear(linOps.q, l, false);
        emitLinear(linOps.k, l, false);
        emitLinear(linOps.v, l, false);
        emitAttn(l);
        emitLinear(linOps.o, l, true);

        emitNorm(byName.ffn_norm.vec1dOff + l * cfg.width, 0, false);
        emitLinear(linOps.gate, l, false);
        emitLinear(linOps.up, l, false);
        {
          const [offA, ba] = nextOp();
          const cnt = T * cfg.ffn;
          const [agx, agy] = grid2D(Math.ceil(cnt / 256));
          uniU32[ba + 0] = cnt;
          uniU32[ba + 1] = 1;
          uniU32[ba + 2] = agx;
          pass.setPipeline(pFfnAct.pipe);
          pass.setBindGroup(0, bgFfnAct, [offA]);
          pass.dispatchWorkgroups(agx, agy);
        }
        emitLinear(linOps.down, l, true);
      } else {
        emitNorm(
          byName.ln1_w.vec1dOff + l * cfg.width,
          byName.ln1_b.vec1dOff + l * cfg.width,
          true,
        );
        emitLinear(linOps.qkv, l, false);
        emitAttn(l);
        emitLinear(linOps.attn, l, true);

        emitNorm(
          byName.ln2_w.vec1dOff + l * cfg.width,
          byName.ln2_b.vec1dOff + l * cfg.width,
          true,
        );
        emitLinear(linOps.up, l, false);
        {
          const [offA, ba] = nextOp();
          const cnt = T * cfg.ffn;
          const [agx, agy] = grid2D(Math.ceil(cnt / 256));
          uniU32[ba + 0] = cnt;
          uniU32[ba + 1] = 0;
          uniU32[ba + 2] = agx;
          pass.setPipeline(pFfnAct.pipe);
          pass.setBindGroup(0, bgFfnAct, [offA]);
          pass.dispatchWorkgroups(agx, agy);
        }
        emitLinear(linOps.down, l, true);
      }
    }

    // 3. Final norm + two-stage (or untied) vocabulary logits for the final token (T - 1)
    emitNorm(0, cfg.arch === 'gpt2' ? cfg.width : 0, cfg.arch === 'gpt2');
    const lastTokOff = (T - 1) * cfg.width;
    if (cfg.token_values > 0 && (cfg.arch === 'gpt2' || cfg.tie_embeddings)) {
      const [off1, b1] = nextOp();
      uniU32[b1 + 0] = cfg.width;
      uniU32[b1 + 1] = cfg.token_values;
      uniU32[b1 + 2] = cfg.vocab;
      uniU32[b1 + 3] = lastTokOff;
      pass.setPipeline(pHead1.pipe);
      pass.setBindGroup(0, bgHead1, [off1]);
      pass.dispatchWorkgroups(cfg.token_values);

      const [off2, b2] = nextOp();
      const [vgx, vgy] = grid2D(cfg.vocab);
      uniU32[b2 + 0] = cfg.width;
      uniU32[b2 + 1] = cfg.token_values;
      uniU32[b2 + 2] = cfg.vocab;
      uniU32[b2 + 3] = 0;
      uniU32[b2 + 4] = vgx;
      pass.setPipeline(pHead2.pipe);
      pass.setBindGroup(0, bgHead2, [off2]);
      pass.dispatchWorkgroups(vgx, vgy);
    } else {
      const [off2, b2] = nextOp();
      const [vgx, vgy] = grid2D(cfg.vocab);
      uniU32[b2 + 0] = cfg.width;
      uniU32[b2 + 1] = 0;
      uniU32[b2 + 2] = cfg.vocab;
      uniU32[b2 + 3] = lastTokOff;
      uniU32[b2 + 4] = vgx;
      pass.setPipeline(pHead2.pipe);
      pass.setBindGroup(0, bgHead2, [off2]);
      pass.dispatchWorkgroups(vgx, vgy);
    }
  }

  let lastScores = null;

  async function runTokens(idList, posOffset) {
    if (lost) throw Error('WebGPU device lost');
    const T = idList.length;
    if (T < 1 || posOffset + T > cfg.max_seq) throw Error('Context full');
    for (let i = 0; i < T; i++) {
      if (idList[i] < 0 || idList[i] >= cfg.vocab) throw Error('Invalid input token');
    }
    const idArr = new Uint32Array(idList);
    device.queue.writeBuffer(idsBuf, 0, idArr);

    // Ensure uniform slab handles arbitrarily deep stacks (e.g. 64-layer 13B > 1024 ops -> chunked if needed).
    const opRef = { v: 0 };
    const cmd = device.createCommandEncoder();
    const pass = cmd.beginComputePass();
    recordForward(pass, T, posOffset, opRef);
    pass.end();
    cmd.copyBufferToBuffer(scoresBuf, 0, readbackBuf, 0, cfg.vocab * 4);
    device.queue.writeBuffer(uniBuf, 0, uniSlab, 0, opRef.v * UNI_STRIDE);
    device.queue.submit([cmd.finish()]);

    await readbackBuf.mapAsync(GPUMapMode.READ);
    lastScores = new Float32Array(readbackBuf.getMappedRange(0, cfg.vocab * 4)).slice();
    readbackBuf.unmap();
    return lastScores;
  }

  return {
    cfg,
    cacheF16,
    async prefill(ids, onLayer) {
      if (!prepared) {
        await prepareAll(onLayer);
      } else if (onLayer) {
        for (let l = 1; l <= cfg.layers; l++) onLayer(l);
      }
      await runTokens(ids, 0);
    },
    async step(id, pos) {
      await runTokens([id], pos);
      return true;
    },
    logits() {
      return lastScores;
    },
    destroy() {
      device.destroy();
    },
  };
}
