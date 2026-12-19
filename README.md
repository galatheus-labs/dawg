# DAWG — Can We Generate Transformer Layers Instead of Storing Them?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25264682.svg)](https://doi.org/10.5281/zenodo.25264682)

**[Try Sketchbook](https://galatheus-labs.github.io/dawg/paper/demo/)** · **[Interactive Tutorial](https://galatheus-labs.github.io/dawg/paper/tutorial.html)** · **[Paper (PDF)](https://galatheus-labs.github.io/dawg/paper/main.pdf)** · **[LaTeX Source (`main.tex`)](paper/main.tex)** · **[Zenodo Record](https://doi.org/10.5281/zenodo.25264682)** · **[Agent & Porting Guide (`AGENTS.md`)](AGENTS.md)**

Every block in a standard transformer reads and writes the same residual stream, yet adjacent attention output matrices in our 24-layer, width-1,024 dense baseline have mean cosine similarity `0.0010`. The **Depth-Autoregressive Weight-Generating Transformer (DAWG)** trains initial vectors for 64-weight tiles, a shared depth transition, and shared decoder banks from scratch through next-token prediction on FineWeb-Edu—so layers evolve in common coordinates without a pretrained teacher.

---

## Key Results (24 layers, width 1,024, FineWeb-Edu 100M targets)

| Model | Block Params | Total Params | Whole-Model Ratio | Validation NLL (3 seeds) | Precision / Schedule |
|---|---:|---:|---:|---:|---|
| Dense baseline | 302.31M | 354.82M | 1.00× | `4.0049 ± 0.0047` | FP16, default LR |
| Tied (1 shared block) | 12.60M | 65.11M | 5.45× | `4.3054 ± 0.0048` | FP16, default LR |
| Tied + LoRA (rank 16, tuned) | 18.89M | 71.40M | 4.97× | `4.1812 ± 0.0058` | FP16, tuned base LR |
| **DAWG, main (tuned)** | **15.78M** | **68.29M** | **5.20×** | **`4.1032 ± 0.0196`** | FP16, 2× LR |
| DAWG, compact ($d=16$, local MLP) | 9.59M | 62.10M | 5.71× | `4.2712 ± 0.0023` | BF16, default LR |
| DAWG ($d=8$, local MLP, stored tables) | 7.94M | 60.46M | 5.87× | `4.3163 ± 0.0103` | BF16, default LR |
| **DAWG ($d=8$ + factor-512 tokens + generated-256 positions)** | **7.94M** | **34.47M** | **10.29×** | **`4.3187 ± 0.0059`** | BF16, default LR |

*Notes:* All 24-layer models preserve the 1,024-feature residual stream across depth. See [Section 7.2](paper/main.pdf#page=13) and the [interactive tutorial](https://galatheus-labs.github.io/dawg/paper/tutorial.html#prediction-quality) for protocol differences across studies.

### Main Findings
1. **Shared decoder coordinates + depth evolution:** Fixed initial codes with rank-16 per-layer adapters (`4.3105`) fall behind plain weight tying (`4.3054`), whereas evolving 16-value codes with the same adapters (`4.2792`) beat plain tying on all three seeds with 24% fewer block parameters. After tuning, the 15.78M-block-parameter hybrid improves over tuned rank-16 tied + LoRA by `0.0780 ± 0.0139` nats (`7.5%` lower perplexity).
2. **Full matrix rank is necessary, not sufficient:** Four-value tile codes with eight decoder banks and rank-16 adapters cap single-layer $W_{\mathrm O}$ rank at `528 / 1,024` (and 24-layer vertically stacked projections at `896 / 1,024`). Doubling decoder banks ($M: 8 \to 16$) and doubling code width ($d: 4 \to 8$) *both* restore full rank `1,024` across all 72 measured matrices, yet more banks worsen loss on every seed (`+0.0065` nats) while wider codes lower loss by `0.0666` nats (`7.94M` block parameters, `38.06×` block compression).
3. **Training horizon reverses decoder rankings:** Cross-tile attention + MLP leads the per-tile local MLP at 10M targets (`-0.0056` nats) but trails by `+0.0728` nats at 100M targets while costing `2.61×` as many weight-generation MACs.
4. **Whole-model compression (`354.82M → 34.47M`):** With 24 blocks reduced to `7.94M` parameters, embeddings and final LayerNorm account for `86.9%` (`52.51M`) of the model. Combining 512-value linear token factorization with 256-value tiled position generation reduces total parameters `10.29×` to `34.47M` (`65.75 MiB` vs. `676.77 MiB` at 16 bits) within `+0.0024 ± 0.0069` nats of stored tables.

---

## Quick Start: Standalone PyTorch Module & Modern Transformers

[`weightlab/standalone_dawg.py`](weightlab/standalone_dawg.py) is a single-file, dependency-free (`torch >= 2.0` only), monkey-patch-free reference implementation of DAWG—bit-exact with the paper's training harness and ready to drop into modern `RMSNorm + RoPE + GQA + SwiGLU` transformers (`DAWGLlamaModel`, `llama_block_specs`) or GPT-2 (`DAWGGPTModel`, `gpt_block_specs`).

Run the built-in verification suite (asserts exact `34,473,184` and `15,779,264` paper parameter counts, Section 10 cached-code + factored-adapter inference equivalence, and a GQA/RoPE/SwiGLU backward step on CPU in `< 2s`):

```sh
python3 -m weightlab.standalone_dawg
```

Minimal PyTorch usage (`RMSNorm + RoPE + GQA + SwiGLU` with 4-group decoupled AdamW and Section 10 cached inference):

```python
import torch
from weightlab.standalone_dawg import DAWGLlamaModel, dawg_optimizer_groups

model = DAWGLlamaModel(
    vocab_size=32000, context=2048, width=1024, heads=16, kv_heads=4,
    layers=24, latent=8, decoder_banks=8, low_rank=16, local_mlp_hidden=32,
    token_rank=512, checkpoint_blocks=True,
)
optimizer = torch.optim.AdamW(dawg_optimizer_groups(model, scale_matched_wd=True))

# Zero-materialization inference: pre-pack z_tilde^(l) once and run bank-projected latent
# matmuls z_tilde @ (D_b^T x) + factored LoRA + two-stage embeddings (5.5x-7.0x fewer block MACs/tok than dense)
model.eval()
latent_cache = model.stack.prepare_latent_cache()
logits = model.forward_cached(torch.randint(0, 32000, (1, 128)), cache=latent_cache)
```

> **Using Claude Code, Codex, Cursor, or Antigravity?** Point your agent at [`AGENTS.md`](AGENTS.md) for the full module map, zero-download verification checks, exact CLI recipes, and the 5 invariants required when porting DAWG to new backbones.

---

## Verify All Paper Tables & Tutorial Measurements

All experimental run ledgers and rank diagnostics are archived in [`results/`](results/) and indexed in [`paper/analysis/run-index.csv`](paper/analysis/run-index.csv). Using Python 3.12 (standard library only for table/tutorial regeneration):

```sh
python3 paper/analysis/prepare.py
python3 paper/analysis/refresh_tutorial.py --check
```

To recompile [`paper/main.pdf`](paper/main.pdf) from source with [Tectonic](https://tectonic-typesetting.github.io/):

```sh
cd paper
tectonic main.tex
```

See [`paper/analysis/README.md`](paper/analysis/README.md) for full details on SVD rank verification ([`verify_ranks.py`](paper/analysis/verify_ranks.py)) and nominal target-coverage replay.

---

## Reproduce Training Runs from Scratch

### 1. Install dependencies & prepare FineWeb-Edu tokens
Data preparation streams the pinned `sample-10BT` snapshot of `HuggingFaceFW/fineweb-edu` (`87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`), partitions documents by exact-text hash (`seed=1234`), and writes memory-mapped `uint16` GPT-2 BPE token arrays matching the SHA-256 digests verified by `prepare.py`:

```sh
pip install -r requirements.txt
python3 -m weightlab.gpt2_data prepare \
  --out build/gpt2_tokens \
  --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 \
  --train-tokens 100M \
  --val-tokens 1M \
  --seed 1234
```

### 2. Zero-download synthetic smoke test (CPU, < 2 seconds)
Verify end-to-end training and dense checkpoint materialization (`export`) without downloading FineWeb-Edu:

```sh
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
```

### 3. Flagship 24-layer FineWeb-Edu training & full-validation commands
Paper tables report deterministic full-split NLL (`evaluate` over all 976 non-overlapping 1,024-token windows = `999,424` targets) across seeds `1234`, `2025`, and `7`:

- **DAWG 34.47M Combined Whole-Model (`10.29×` total compression, `4.3187 ± 0.0059` NLL, BF16):**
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
- **DAWG Main, Tuned (`15.78M` block params, `68.29M` total, `4.1032 ± 0.0196` NLL, FP16):**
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
- **1.31B Shape on One 24 GB GPU (`143.32M` stored params, `9.48 GB` peak VRAM, `4.1079` NLL, FP16 + weight-norm + FP32 gen):**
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
- **Baselines, ablations & multi-billion 24 GB GPU scaling recipes (`Dense 355M`, `Tied + LoRA rank 16`, quantization, and scaling rules for `width = 2048–4096+`):**
  See [`AGENTS.md`](AGENTS.md) (Sections 3–5) or run `--help` on any `weightlab.dawg_*` entry point (`dawg_ext`, `dawg_ext_quant`, `dawg_v4`, `dawg_v4_embeddings`, `dawg_v4_attention`, `dawg_v4_tile_ids`).

---

## Repository Structure

```text
.
├── AGENTS.md                     # Coding-agent guide: architecture, exact CLI recipes & porting rules
├── index.html                    # Redirects GitHub Pages root to the interactive tutorial
├── paper/
│   ├── tutorial.html             # Self-contained offline/online interactive tutorial
│   ├── main.pdf                  # Compiled 25-page manuscript
│   ├── main.tex                  # LaTeX manuscript source
│   ├── results.tex               # Auto-generated macros/tables from prepare.py
│   ├── references.bib            # Bibliography
│   └── analysis/                 # Deterministic table, tutorial, and SVD rank verification scripts
├── results/                      # Archived JSONL/CSV experiment ledgers & rank diagnostics
└── weightlab/
    ├── standalone_dawg.py        # Dependency-free PyTorch reference (GPT-2 & RMSNorm/RoPE/GQA/SwiGLU)
    └── ...                       # Archival training, FineWeb-Edu data prep, and quantization modules
```

---

## Citation

```bibtex
@misc{guarraci2026dawg,
  title  = {{DAWG}: Can We Generate Transformer Layers Instead of Storing Them?},
  author = {Guarraci, Brian},
  year   = {2026},
  note   = {Galatheus Technical Report},
  doi    = {10.5281/zenodo.25264682},
  url    = {https://doi.org/10.5281/zenodo.25264682}
}
```

## License

Code is released under the [MIT License](LICENSE). The manuscript and interactive tutorial are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
