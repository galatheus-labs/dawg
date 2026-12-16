# DAWG — Can We Generate Transformer Layers Instead of Storing Them?

**[Interactive Tutorial](https://galatheus-labs.github.io/dawg/paper/v4/tutorial.html)** · **[Paper (PDF)](https://galatheus-labs.github.io/dawg/paper/v4/main.pdf)** · **[LaTeX Source (`main.tex`)](paper/v4/main.tex)**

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

*Notes:* All 24-layer models preserve the 1,024-feature residual stream across depth. See [Section 7.2](paper/v4/main.pdf#page=13) and the [interactive tutorial](https://galatheus-labs.github.io/dawg/paper/v4/tutorial.html#prediction-quality) for protocol differences across studies.

### Main Findings
1. **Shared decoder coordinates + depth evolution:** Fixed initial codes with rank-16 per-layer adapters (`4.3105`) fall behind plain weight tying (`4.3054`), whereas evolving 16-value codes with the same adapters (`4.2792`) beat plain tying on all three seeds with 24% fewer block parameters. After tuning, the 15.78M-block-parameter hybrid improves over tuned rank-16 tied + LoRA by `0.0780 ± 0.0139` nats (`7.5%` lower perplexity).
2. **Full matrix rank is necessary, not sufficient:** Four-value tile codes with eight decoder banks and rank-16 adapters cap single-layer $W_{\mathrm O}$ rank at `528 / 1,024` (and 24-layer vertically stacked projections at `896 / 1,024`). Doubling decoder banks ($M: 8 \to 16$) and doubling code width ($d: 4 \to 8$) *both* restore full rank `1,024` across all 72 measured matrices, yet more banks worsen loss on every seed (`+0.0065` nats) while wider codes lower loss by `0.0666` nats (`7.94M` block parameters, `38.06×` block compression).
3. **Training horizon reverses decoder rankings:** Cross-tile attention + MLP leads the per-tile local MLP at 10M targets (`-0.0056` nats) but trails by `+0.0728` nats at 100M targets while costing `2.61×` as many weight-generation MACs.
4. **Whole-model compression (`354.82M → 34.47M`):** With 24 blocks reduced to `7.94M` parameters, embeddings and final LayerNorm account for `86.9%` (`52.51M`) of the model. Combining 512-value linear token factorization with 256-value tiled position generation reduces total parameters `10.29×` to `34.47M` (`65.75 MiB` vs. `676.77 MiB` at 16 bits) within `+0.0024 ± 0.0069` nats of stored tables.

---

## Verify All Paper Tables & Tutorial Measurements

All experimental run ledgers and rank diagnostics are archived in [`results/`](results/) and indexed in [`paper/v4/analysis/run-index.csv`](paper/v4/analysis/run-index.csv). Using Python 3.12 (standard library only for table/tutorial regeneration):

```sh
python3 paper/v4/analysis/prepare.py
python3 paper/v4/analysis/refresh_tutorial.py --check
```

To recompile [`paper/v4/main.pdf`](paper/v4/main.pdf) from source with [Tectonic](https://tectonic-typesetting.github.io/):

```sh
cd paper/v4
tectonic main.tex
```

See [`paper/v4/analysis/README.md`](paper/v4/analysis/README.md) for full details on SVD rank verification ([`verify_ranks.py`](paper/v4/analysis/verify_ranks.py)) and nominal target-coverage replay.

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

### 2. Example training entry points
- **Main study & transition controls (`weightlab.dawg_ext` / `weightlab.predict_gpt2`):**
  ```sh
  python3 -m weightlab.dawg_ext --help
  python3 -m weightlab.dawg_ext_quant --help
  ```
- **Short-code & local-MLP decoder studies (`weightlab.dawg_v4`):**
  ```sh
  python3 -m weightlab.dawg_v4 --help
  python3 -m weightlab.dawg_v4_attention --help
  python3 -m weightlab.dawg_v4_tile_ids --help
  ```
- **Token factorization & generated position embeddings (`weightlab.dawg_v4_embeddings`):**
  ```sh
  python3 -m weightlab.dawg_v4_embeddings --help
  ```

---

## Repository Structure

```text
.
├── index.html                    # Redirects GitHub Pages root to the interactive tutorial
├── paper/v4/
│   ├── tutorial.html             # Self-contained offline/online interactive tutorial
│   ├── main.pdf                  # Compiled 25-page manuscript
│   ├── main.tex                  # LaTeX manuscript source
│   ├── results.tex               # Auto-generated macros/tables from prepare.py
│   ├── references.bib            # Bibliography
│   └── analysis/                 # Deterministic table, tutorial, and SVD rank verification scripts
├── results/                      # Archived JSONL/CSV experiment ledgers & rank diagnostics
└── weightlab/                    # PyTorch model, data preparation, training, and quantization code
```

---

## Citation

```bibtex
@misc{guarraci2026dawg,
  title  = {{DAWG}: Can We Generate Transformer Layers Instead of Storing Them?},
  author = {Guarraci, Brian},
  year   = {2026},
  note   = {Galatheus Technical Report},
  url    = {https://github.com/galatheus-labs/dawg}
}
```

## License

Code is released under the [MIT License](LICENSE). The manuscript and interactive tutorial are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
