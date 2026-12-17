# AGENTS.md — Coding-Agent Guide for DAWG

This guide is structured for coding agents (Claude Code, Codex, Cursor, Antigravity) asked to **verify**, **reproduce**, or **port/extend** the **Depth-Autoregressive Weight-Generating Transformer (DAWG)** to new transformer backbones (e.g., LLaMA, Qwen, Mistral, `RMSNorm + RoPE + GQA + SwiGLU`).

---

## 1. Which Module Should You Use?

The repository contains two complementary Python entry points under `weightlab/`:

1. **Porting, extending, or embedding DAWG into a modern transformer → [`weightlab/standalone_dawg.py`](weightlab/standalone_dawg.py)**
   - **Start here** for any new model architecture or library integration.
   - Single-file, dependency-free (`torch >= 2.0` only), monkey-patch-free reference implementation that is **bit-exact** with the paper's training harness.
   - Includes `TensorSpec`, `gpt_block_specs()`, `llama_block_specs()` (`RMSNorm + RoPE + GQA + SwiGLU`), `TensorFamilyGenerator`, `DAWGStackGenerator`, `FactorizedEmbedding` (both training materialization and two-stage zero-buffer inference), `TiledPositionEmbedding`, `dawg_optimizer_groups()`, `DAWGGPTModel`, and `DAWGLlamaModel`.

2. **Reproducing archived FineWeb-Edu runs & paper tables → `predict_gpt2.py` + `dawg_*` wrappers + `paper/analysis/`**
   - `weightlab/predict_gpt2.py`: Base GPT-2 training, full-validation evaluation, and dense checkpoint export harness.
   - `weightlab/dawg_ext.py`: Main study (`d = 16`, asymmetric adapters, FFN decoder residuals) and transition controls (`recurrent`, `direct`, `none`, cross-tile/depth attention, KV memory, partial layer sharing).
   - `weightlab/dawg_ext_quant.py`: Post-training groupwise round-to-nearest quantization sweep (`16` down to `2` bits).
   - `weightlab/dawg_v4.py`: Short-code (`d = 4, 8, 16`) and zero-initialized local-MLP / row-attention decoder experiments.
   - `weightlab/dawg_v4_embeddings.py`: Combined whole-model compression (`d = 8` blocks + 512-rank token factorization + 256-value tiled position generation → `34,473,184` parameters, `10.29×` compression).
   - `weightlab/dawg_v4_attention.py`, `dawg_v4_attention_mlp.py`, `dawg_v4_positions.py`, `dawg_v4_tile_ids.py`: Decoder trade-off and discrete tile-ID ablations.

> **Important CLI detail:** The defaults inside `predict_gpt2.py` correspond to a tiny 8-layer smoke-test prototype (`--history 2 --decoder-banks 1 --predictor-hidden 32`, without `--depth-key` or 4-group LRs). Always use the explicit paper flags in Section 3 below when reproducing 24-layer experiments, and load/evaluate/export checkpoints through the same wrapper module (`dawg_ext`, `dawg_v4`, or `dawg_v4_embeddings`) that created them.

---

## 2. Zero-Download Verification (Runs in < 5 Seconds on CPU)

Run these four checks before or after making changes—none require a GPU or dataset download:

```sh
# 1. Verify exact paper parameter counts (34,473,184 combined; 15,779,264 Main blocks),
#    Section 10 cached-inference equivalence, and GQA/RoPE/SwiGLU training step:
python3 -m weightlab.standalone_dawg

# 2. Run an end-to-end synthetic train + dense materialization export test on CPU:
TMP_RUN=$(mktemp -d)
python3 -m weightlab.dawg_v4_embeddings \
  --decoder-mix local-mlp --decoder-hidden 16 \
  --token-mode factor --token-values 64 --position-values 64 \
  train --synthetic --out "$TMP_RUN/run" --device cpu \
  --layers 4 --width 128 --heads 4 --context 64 --vocab 512 --tile 64 \
  --mode latent --history 1 --seeds 1 --latent 8 --low-rank 8 \
  --predictor-hidden 64 --transition-layers 2 --decoder-banks 2 \
  --depth-key --checkpoint-blocks \
  --lr 3e-4 --generator-lr 1e-2 --low-rank-lr 1e-2 --transition-lr 5e-4 \
  --steps 2 --eval-every 2 --batch 2 --eval-batches 1
python3 -m weightlab.dawg_v4_embeddings export \
  --checkpoint "$TMP_RUN/run/final.pt" --out "$TMP_RUN/dense.pt"
rm -rf "$TMP_RUN"

# 3. Regenerate paper/results.tex from results/ and verify all paper & tutorial numbers:
python3 paper/analysis/prepare.py
python3 paper/analysis/refresh_tutorial.py --check
```

---

## 3. Exact Reproduction Commands for Flagship Paper Models

### Step A: Prepare the pinned FineWeb-Edu 100M-token split
```sh
pip install -r requirements.txt
python3 -m weightlab.gpt2_data prepare \
  --out build/gpt2_tokens \
  --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 \
  --train-tokens 100M \
  --val-tokens 1M \
  --seed 1234
```

### Step B: Train & evaluate on the full 976-window validation split (`999,424` targets)
Paper tables report `full_val.json` (`evaluate` subcommand on `final.pt`) over seeds `1234`, `2025`, and `7` (`6,104` optimizer steps × `16` sequences × `1,024` tokens = `100,007,936` nominal targets):

1. **DAWG 34.47M Whole-Model Combined (`10.29×` total compression, `4.3187 ± 0.0059` NLL, BF16):**
   ```sh
   python3 -m weightlab.dawg_v4_embeddings \
     --decoder-mix local-mlp --decoder-hidden 32 \
     --token-mode factor --token-values 512 --position-values 256 \
     train --data build/gpt2_tokens --out build/runs/dawg_34m_combined_s1234 --seed 1234 \
     --layers 24 --width 1024 --heads 16 --context 1024 --vocab 50257 --tile 64 \
     --mode latent --history 1 --seeds 1 --latent 8 --low-rank 16 \
     --predictor-hidden 256 --transition-layers 2 --decoder-banks 8 \
     --depth-key --checkpoint-blocks \
     --lr 3e-4 --generator-lr 1e-2 --low-rank-lr 1e-2 --transition-lr 5e-4 --weight-decay 0.01 \
     --amp bf16 --skip-nonfinite-grads --batch 8 --accum 2 --steps 6104 --warmup 200 --eval-every 250

   python3 -m weightlab.dawg_v4_embeddings evaluate \
     --checkpoint build/runs/dawg_34m_combined_s1234/final.pt --data build/gpt2_tokens --amp bf16
   ```
   *(Drop `--token-mode`, `--token-values`, and `--position-values`—or run via `weightlab.dawg_v4`—for the stored-table `60.46M` / `7.94M`-block `d = 8` local-MLP model at `4.3163 ± 0.0103` NLL.)*

2. **DAWG Main, Tuned (`15.78M` block params, `68.29M` total, `5.20×` total compression, `4.1032 ± 0.0196` NLL, FP16):**
   ```sh
   python3 -m weightlab.dawg_ext train \
     --data build/gpt2_tokens --out build/runs/dawg_main_tuned_s1234 --seed 1234 \
     --layers 24 --width 1024 --heads 16 --context 1024 --vocab 50257 --tile 64 \
     --mode latent --history 1 --seeds 1 --latent 16 --low-rank 0 \
     --qkv-low-rank 32 --attn-low-rank 32 --mlp-low-rank 30 --lora-alpha 16 --decoder-residual mlp \
     --predictor-hidden 256 --transition-layers 2 --decoder-banks 8 \
     --depth-key --checkpoint-blocks \
     --lr 6e-4 --generator-lr 2e-2 --low-rank-lr 2e-2 --transition-lr 1e-3 --weight-decay 0.01 \
     --amp fp16 --skip-nonfinite-grads --batch 8 --accum 2 --steps 6104 --warmup 200 --eval-every 250

   python3 -m weightlab.dawg_ext evaluate \
     --checkpoint build/runs/dawg_main_tuned_s1234/final.pt --data build/gpt2_tokens --amp fp16
   ```

3. **Tied + LoRA Rank 16, Tuned Baseline (`18.89M` block params, `71.40M` total, `4.1812 ± 0.0058` NLL, FP16):**
   ```sh
   python3 -m weightlab.dawg_ext train \
     --data build/gpt2_tokens --out build/runs/tied_lora16_tuned_s1234 --seed 1234 \
     --layers 24 --width 1024 --heads 16 --context 1024 --vocab 50257 \
     --mode tied --low-rank 16 --checkpoint-blocks \
     --lr 6e-4 --low-rank-lr 1e-2 --weight-decay 0.01 \
     --amp fp16 --skip-nonfinite-grads --batch 8 --accum 2 --steps 6104 --warmup 200 --eval-every 250
   ```

4. **Dense 355M Baseline (`302.31M` block params, `354.82M` total, `4.0049 ± 0.0047` NLL, FP16):**
   ```sh
   python3 -m weightlab.dawg_ext train \
     --data build/gpt2_tokens --out build/runs/dense_s1234 --seed 1234 \
     --layers 24 --width 1024 --heads 16 --context 1024 --vocab 50257 \
     --mode dense --checkpoint-blocks \
     --lr 3e-4 --weight-decay 0.01 \
     --amp fp16 --skip-nonfinite-grads --batch 8 --accum 2 --steps 6104 --warmup 200 --eval-every 250
   ```

---

## 4. Five Non-Obvious Invariants When Porting DAWG to Modern Transformers

If you port DAWG to LLaMA, Qwen, Mistral, ViT, or MoE backbones (or extend [`DAWGLlamaModel`](weightlab/standalone_dawg.py)), preserve all five invariants below—breaking any one of them degrades convergence or blows up GPU memory:

1. **Use the 4-group decoupled AdamW learning-rate split (`dawg_optimizer_groups`):**
   - Generated weights $z \cdot D_b^\top$ and adapters $U V^\top$ are bilinear products of small random factors. Under a single `3e-4` AdamW learning rate, DAWG underfits badly.
   - Always split parameters into:
     - `base` (embeddings, final RMSNorm/LayerNorm, untied LM head): `3e-4`
     - `seed_decoder` (`seed` codes, `decoder_banks`, `local_mlp`, `decoder_residual`): `1e-2` (`~33×` base LR)
     - `transition` (depth transition MLP): `5e-4`
     - `low_rank` (`low_rank_u`, `low_rank_v`): `1e-2`
   - For longer horizons or high `generator_lr`, pass `scale_matched_wd=True` to `dawg_optimizer_groups()` so decoupled weight decay on bilinear groups scales by `base_lr / (2 * group_lr)` instead of over-shrinking generated weights.

2. **Preserve zero/near-identity initializations and post-LoRA residual scaling:**
   - `TensorSpec` scaling applies **after** combining bank output and LoRA:
     $$W^{(\ell)} = \bigl(\mathrm{decode}(\tilde{z}^{(\ell)}) + \tfrac{\alpha}{r} U^{(\ell)} V^{(\ell)\top}\bigr) \cdot \mathrm{scale} + \mathrm{offset}.$$
   - Output projections that add directly into the residual stream (`attn_w` / `o_proj` and `down_w` / `down_proj`) **must** use `scale = 0.02 / sqrt(2 * layers)`; other projections use `scale = 0.02`.
   - 1D RMSNorm / LayerNorm gain vectors use `seed = 0`, `scale = 0.02`, `offset = 1.0` (starting identically at `1.0`) and **bypass** `LocalTileMLP` and multi-bank decoding.
   - Initialize `LocalTileMLP.out.weight = 0`, `low_rank_v = 0`, and `transition[-1].weight ~ N(0, (0.05 / sqrt(H))^2)` so layer evolution starts near identity.
   - In `TensorFamilyGenerator.advance_state()`, pass the **unmixed** recurrent code $z^{(\ell)}$ to layer $\ell + 1$, and apply `LocalTileMLP` only on the readout branch $\tilde{z}^{(\ell)} = z^{(\ell)} + h_f(z^{(\ell)})$.

3. **Respect the bank-rank and per-tile bottleneck ceilings (`M * d >= B` and `d >= 8`):**
   - With tile length $B = 64$, $M$ cyclic Latin-square banks (`(row_tile + col_tile) % M`), and $d$-value codes, a matrix of shape $(R, C)$ with $C_t = C / B$ tiles per row has decoded rank ceiling $\min(R, C, M \cdot d \cdot C_t)$ before adding rank-$r$ LoRA, and stacked cross-layer rank ceiling $\min(C, M \cdot d) + L r$ when $M \cdot d < B$.
   - Ensure matrix input dimension `cols` (`width` and `intermediate_size`) is divisible by `tile` (`64`), choose $M \cdot d \ge B$ (e.g., $M = 8, d = 8 \implies M d = 64$), and avoid $d = 4$ even if $M = 16$ restores matrix rank (per-tile mutual information, not matrix rank alone, bottlenecks quality at $d = 4$).
   - Unfused projections (`q_proj`, `k_proj`, `v_proj` in GQA and `gate_proj`, `up_proj` in SwiGLU) should be registered as **separate** `TensorSpec` families (as in `llama_block_specs()`) so each matrix family gets its own coordinate subspace and clean `(rows, cols)` Latin-square tiling—even when `kv_heads < heads`.

4. **Checkpoint `(generate_layer + block_fn)` per layer during training:**
   - Without activation checkpointing, PyTorch autograd retains all $L$ materialized $(R, C)$ weight tensors across the forward pass, negating DAWG's parameter memory savings during training.
   - `DAWGStackGenerator.forward_blocks(..., checkpoint_blocks=True)` wraps each layer's weight generation and block forward pass inside `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`, keeping only one block's materialized matrices live at a time.

5. **Use bank-projected latent GEMV (`z_tilde (D_b^T x)`), factored adapters, and two-stage embeddings at inference (Section 10):**
   - Never materialize the full `[vocab_size, width]` table, `U @ V^T` adapter matrices, or `64`-weight 2D tiles during cached deployment:
     - Call `cache = model.stack.prepare_latent_cache()` once at model load (`72.08 MiB` at $d = 8$ 16-bit for 24 layers, pre-packing 2D refined codes by row residue `row % M` and pre-decoding 1D norm/bias vectors).
     - Because `(z_{i,s} D_{b(i,s)}^T) x_s = z_{i,s} (D_{b(i,s)}^T x_s)`, `linear_from_refined()` projects each `64`-feature input strip through the `M = 8` tiny `64 × d` banks once and multiplies directly in `d`-value latent space via `torch.bmm`—eliminating single-block `[rows, cols]` weight scratch buffers and cutting 2D block MACs/token **below dense** (`55.05M` vs. `301.99M` = **`5.49×` fewer MACs/token** on `355M d=8`; `0.922B` vs. `6.476B` = **`7.02×` fewer** on `7B d=8`; `0.994B` vs. `6.979B` = **`7.02×` fewer** on `8B d=8`).
     - Execute `FactorizedEmbedding.embed_two_stage(ids)` and `logits_two_stage(hidden)` to eliminate the `[vocab_size, width]` token buffer (`forward_cached()` implements this end-to-end for both `DAWGGPTModel` and `DAWGLlamaModel`).

---

## 5. Billion-Scale Recipes & Fitting Large Shapes on One 24 GB GPU

Dense FP32-master AdamW pretraining requires `16 bytes × dense_params` before a single activation tensor (`~21 GB` at `1.31B`, `>100 GB` at `6.65B+`), exhausting a 24 GB GPU even at microbatch 1. Because DAWG stores only initial codes (`O(w²)` independent of depth `L`), thin adapters (`O(L w r)` linear in width `w`), and `O(1)` shared generator networks—and materializes **one block at a time** inside per-layer activation checkpointing—multi-billion-parameter shapes fit on a single 24 GB GPU.

### A. Archived `1.31B` 100M-Token Run (`9.48 GB` peak VRAM, `4.1079` val NLL on one RTX 4090)
When training billion-parameter widths in **FP16** (`weightlab.dawg_ext`), enable **both** `--weight-norm` and `--generator-fp32` (omitting them caused non-finite loss at step 683 in the archived control `s1p3b_dawg_d16_r32_b8_mlp__s1234`):

```sh
python3 -m weightlab.dawg_ext \
  --weight-norm --generator-fp32 \
  train --data build/gpt2_tokens --out build/runs/dawg_1p3b_s1234 --seed 1234 \
  --layers 24 --width 2048 --heads 16 --context 1024 --vocab 50257 --tile 64 \
  --mode latent --history 1 --seeds 1 --latent 16 --low-rank 32 --lora-alpha 16 --decoder-residual mlp \
  --predictor-hidden 256 --transition-layers 2 --decoder-banks 8 \
  --depth-key --checkpoint-blocks \
  --lr 3e-4 --generator-lr 1e-2 --low-rank-lr 1e-2 --transition-lr 5e-4 --weight-decay 0.01 \
  --amp fp16 --skip-nonfinite-grads --batch 8 --accum 2 --steps 6104 --warmup 200 --eval-every 250
```

### B. Four Scaling Rules When Taking the Whole-Model Recipe (`d = 8` Local-MLP) to Wider/Deeper Shapes
If an agent scales `weightlab.dawg_v4_embeddings` or `standalone_dawg` (`DAWGGPTModel` / `DAWGLlamaModel`) beyond `(L = 24, width = 1024)` (e.g., `width = 2048` or `4096`, `L = 32` to `64`), apply all four adjustments below:

1. **Scale `--position-values = max(256, width // 8)` (keep `d_pos >= 8` per positional tile):**
   - Block matrices with `d = 8, M = 8` maintain full rank ceiling (`M * d = 64 = tile`) at *any* width `w`.
   - However, `TiledPositionEmbedding` splits each `width`-wide row across `width // 64` tiles with **no LoRA adapter**. Leaving `--position-values 256` while widening `width` to `4096` (`64` tiles/row) silently drops each positional tile code from `16` values to `4` (`M * d_pos = 32 < 64`), capping every 64-feature strip at half rank (`32 / 64`). Setting `--position-values 512` at `width = 4096` restores `d_pos = 8` and full `64 / 64` strip rank for only `+0.27M` parameters.

2. **Scale the 4-group learning rates with `(L, width)` and pass `--scale-matched-wd`:**
   - Wider projections (`width > 1024`) increase matmul/logit spectral scale by `sqrt(width / 1024)`, and deeper stacks (`L > 24`) compound `L - 1` recurrent transition steps:
     - `--lr` (base): scale by `~sqrt(1024 / width)` (`3e-4` at `w=1024` → `2e-4` at `w=2048` → `1.2e-4` at `w=4096`), and raise `--warmup` (`200 → 400`).
     - `--generator-lr` & `--low-rank-lr`: scale by `~sqrt(1024 / width)` (`1e-2` at `w=1024` → `7e-3` at `w=2048` → `5e-3` at `w=4096`), preserving the `~33×–42×` factor-to-base step ratio.
     - `--transition-lr`: scale by `~24 / L` (`5e-4` at `L=24` → `3.5e-4` at `L=32` → `2e-4` at `L=64`).
   - **Always enable `--scale-matched-wd`** (or `scale_matched_wd=True` in `dawg_optimizer_groups()`): at `--lr 1.2e-4` vs. `--generator-lr 5e-3`, unscaled `--weight-decay 0.01` decays bilinear factors `83×` faster per step than a dense matrix.
   - Prefer **`--amp bf16 --skip-nonfinite-grads --checkpoint-blocks`** on native-BF16 GPUs.

3. **Watch the tied token-head subspace ratio (`token_values / width`):**
   - `--token-values 512` maximizes whole-model compression (`50%` of residual width at `w = 1024`, dropping to `12.5%` at `w = 4096`). When benchmarking new large widths, test `--token-values 512` alongside `width // 4` (e.g., `1024` at `w = 4096`) to separate block-generation capacity from tied output-head rank.

4. **24 GB GPU VRAM accounting & microbatch (`--batch` / `--accum`) selection:**
   - Peak training VRAM with `--checkpoint-blocks` is governed by four terms:
     1. `16 bytes × stored_params` (FP32 master weights + gradients + 2 AdamW moments),
     2. `(L - 1) × initial_codes × 4 bytes` (FP32 `z^(l)` tile-code states saved at the `L - 1` checkpoint boundaries—e.g. `6.34 GB` at `L = 64, w = 4096` vs. `1.93 GB` for params + AdamW!),
     3. One active materialized block (`12 × w² × 2 bytes` in BF16, plus backward grads) and `[vocab, width]` token reconstruction if tied,
     4. Per-layer boundary activations (`L × batch × context × width × 4 bytes`) and logits.
   - Keep `batch × accum = 16` (`16,384` tokens/step at `context = 1024`): use `--batch 8 --accum 2` at `w <= 2048`, and **`--batch 2 --accum 8`** (or `--batch 1 --accum 16`) at `w = 4096` so peak allocation stays comfortably inside 24 GB. To test VRAM and throughput on any new `(L, width)` shape in `< 2 minutes` before downloading data, run `--synthetic --steps 20 --eval-every 20`.

