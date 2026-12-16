# DAWG experiment analysis

[Paper](../main.pdf) · [Tutorial](../tutorial.html) · [Source](../main.tex)


## Compare the studies

The [adjacent-layer comparison](../tutorial.html#weight-similarity) uses training seed 1234, the only seed available for the generator-only model. For each of six models, [refresh_tutorial.py](refresh_tutorial.py) averages the 23 adjacent-pair measurements in [the archived results](../../../results/dawg_ext/runs.jsonl) separately for each of four projections. Cosine compares flattened matrices in their original coordinates. Relative change divides the Frobenius norm of the difference by that of the preceding matrix before averaging. No hidden-unit alignment is applied.

The [short-code analysis](short_codes.py) checks 24 evaluations at 611 steps. Within each seed it compares four code widths with and without a 32-unit residual MLP. The [cost comparison](tradeoffs.py) adds attention followed by an MLP at widths 4 and 16. Its six configurations share 12 runs with the short-code comparison. The [decoder studies](decoder_studies.py) also cover other MLP sizes, direct attention, position signals and discrete tile identifiers.

The [longer comparisons](confirmation.py) check eight decoder designs after 6,104 steps, including the two interventions on decoder rank. The chart compares width 4 with 16 at steps 250 through 6,000 in increments of 250 for all three seeds. The separate comparison with attention also includes step 6,104. Repeated measurements within a run are correlated. Only the full evaluation over 999,424 targets supplies final scores. Failed and stopped attempts remain separate from successful replacements.

The same script checks the 54 embedding comparisons at 10M targets and the four combinations of token and position representations on three seeds at 100M. The latter compare against fresh runs with the same eight-value DAWG blocks and full tables. The optimizer records place the embedding parameters and final normalization in the base group at a peak rate of 0.0003. Block codes and decoders used 0.01. Compute the combined effect separately for each seed before averaging. The dense model supplies the denominator for parameter ratios. Memory is the largest peak allocation across the three training runs, in decimal GB. Times include periodic validation and exclude the separate final evaluation.

## Verify projection ranks

The paper and tutorial use [projection diagnostics](../../../results/dawg_v4/projection_ranks.csv) and [bank comparisons](../../../results/dawg_v4/banks/projection_ranks.csv). The analysis compares the input checkpoint hashes with the receipts and checks the singular-value cutoff. To repeat the SVDs, point the [reconstruction script](verify_ranks.py) at the directory containing one subdirectory per run. The calculation used Python 3.12, PyTorch 2.5.1 and NumPy 2.5.5.

```sh
python3.12 paper/v4/analysis/verify_ranks.py "$DAWG_ARCHIVE"
python3.12 paper/v4/analysis/verify_ranks.py "$DAWG_ARCHIVE" --banks
```

Both commands check SHA-256 digests and reconstruct the projections in FP64. They count singular values above 1e-10 times the largest for each matrix. The first writes 120 single-layer and nine stacked measurements from five checkpoints. The second writes 144 single-layer measurements from the six checkpoints that double either the code width or the decoder count.

## Recompute the measurements

Run from the repository root with Python 3.12 and Tectonic.

```sh
python3 paper/v4/analysis/prepare.py
python3 paper/v4/analysis/refresh_tutorial.py
python3 paper/v4/analysis/refresh_tutorial.py --check
cd paper/v4
tectonic main.tex
```

The [table generator](prepare.py) checks validation sizes, common token hashes, parameter totals and hardware. It writes the numerical tables and [run index](run-index.csv). Paths in the index are relative to the results directory. A suffix after `#` identifies one measurement within a file. Several files can describe the same experiment.

The [tutorial generator](refresh_tutorial.py) selects the measurements needed for the examples. The public data use descriptive model names and aggregate the full set of training outcomes by depth. When adding measurements, check the explanatory prose before sharing.

## Replay nominal target coverage

The following reproduces the data coverage calculation in Appendix D with NumPy 2.5.5. It counts unique target positions in the scheduled training windows before skipped updates.

```python
import numpy as np

for seed in (7, 1234, 2025):
    rng = np.random.default_rng(seed + 123)
    starts = np.sort(rng.integers(0, 100_000_000 - 1024, size=16 * 6104))
    covered = 1024 + np.minimum(1024, np.diff(starts)).sum()
    print(seed, covered)
```

The expected counts are 63,190,589, 63,331,102 and 63,145,896, respectively.
