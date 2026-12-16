"""Reconstruct archived final projections in FP64 and record singular-value diagnostics."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT/'results'/'dawg_v4'
sys.path.insert(0, str(ROOT))
from weightlab import dawg_v4 as dawg

RTOL = 1e-10


def measure(matrix):
    singular = np.linalg.svd(matrix.numpy(), compute_uv=False)
    relative = singular/singular[0]
    rank = int(np.count_nonzero(relative > RTOL))
    return dict(rank=rank, smallest_retained=relative[rank-1],
                largest_discarded=relative[rank] if rank < len(relative) else 0.0)


@torch.no_grad()
def inspect(archive, run):
    name = run['name']
    file = archive/name/'final.pt'
    with file.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    assert digest == run['sha256']['final.pt']
    with dawg.installed():
        model = dawg.pg.load_model(file, torch.device('cpu')).eval().double()
    config = model.c
    assert (config.layers, config.width, config.tile, config.low_rank, config.decoder_banks) == (24,1024,64,16,run.get('banks',8))
    assert (config.latent, config.decoder_mix, config.decoder_hidden) == (run['latent'],'local-mlp',32)
    assert config.decoder_residual == 'none'
    stack = config.latent == 4 and config.decoder_banks == 8
    for family in (['attn_w','qkv_w','up_w'] if stack else ['attn_w']):
        gen = model.generators[family]
        history, weights = (), []
        meta = dict(name=name, sha256=digest, family=family, rtol=RTOL)
        for layer in range(config.layers):
            matrix, state = gen(layer, history)
            history = (state,)
            if family == 'attn_w':
                yield dict(**meta, layer=layer, **measure(matrix))
            if stack:
                weights.append(matrix)
        if weights:
            yield dict(**meta, layer='stack', **measure(torch.cat(weights)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--banks', action='store_true', help='Measure the 100M bank-count study separately')
    args = p.parse_args()
    rows = []
    sources = ('banks/runs.jsonl',) if args.banks else ('runs.jsonl','long/runs.jsonl')
    for source in sources:
        for r in map(json.loads, (RESULTS/source).read_text().splitlines()):
            if (r['status'] != 'full' or (r['mix'],r['hidden'],r['depth']) != ('local-mlp',32,1)):
                continue
            if not (args.banks or (r['group']=='width4' and r['precision']=='bf16') or
                    (r['seed']==2025 and (r['group'], r['latent']) in [('screen10m',8),('confirm100m',16)])):
                continue
            print('Checking', r['name'], flush=True)
            for result in inspect(args.archive, r):
                rows.append(result)
                if result['layer'] in (0,23,'stack'):
                    print(result['family'],result['layer'],result['rank'],flush=True)
    assert len(rows) == (6*24 if args.banks else 2*24 + 3*27)
    dest = RESULTS / ('banks/projection_ranks.csv' if args.banks else 'projection_ranks.csv')
    with dest.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
