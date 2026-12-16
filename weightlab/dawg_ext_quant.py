"""Storage comparison: a quantized dense model against a generated model of the same bytes.

Post-training quantization of a finished checkpoint, followed by the same full-validation
evaluation the backlog uses. It works on any checkpoint the extension trainer writes:

  dense / tied   the block matrices are quantized;
  DAWG           the *stored* parameters are quantized (seed codes, decoders, transition,
                 adapters) and the layer weights are then generated from them as usual, so
                 this also measures how much quantization the compact form itself tolerates.

Quantizer: symmetric uniform, round to nearest, one scale per group of `--group` consecutive
entries (default 256), with the clipping range chosen per group to minimize squared error.
No calibration data is used. This is a plain baseline: calibrated methods such as GPTQ or
AWQ do better at 4 bits and below, so low-bit dense numbers here are pessimistic for dense.

Bytes: a tensor with n entries costs n * bits + 16 * ceil(n / group) bits. Vectors (biases,
norms) and, unless --embeddings is given, the token and position embeddings stay at 16 bits.

  python -m weightlab.dawg_ext_quant --checkpoint RUN/final.pt --data build/gpt2_tokens \
      --bits 16 8 6 5 4 3 2 --out RUN/quant.json
"""
from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from . import predict_gpt2 as pg
from .dawg_ext import installed

EMBEDDINGS = ('tokens.', 'positions.')
CLIPS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)


def quantize_tensor(w: torch.Tensor, bits: int, group: int = 256) -> torch.Tensor:
    """Round `w` to a symmetric `bits`-bit grid with one scale per `group` entries."""
    if bits >= 16:
        return w.half().to(w.dtype)
    flat = w.detach().float().flatten()
    pad = (-flat.numel()) % group
    x = torch.nn.functional.pad(flat, (0, pad)).view(-1, group)
    levels = 2 ** (bits - 1) - 1 if bits > 1 else 1          # 1 bit: sign times a scale
    peak = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    best, best_err = None, None
    for clip in CLIPS:
        scale = (peak * clip / levels).half().float().clamp_min(1e-12)   # the scale is stored in 16 bits
        if bits > 1:
            q = (x / scale).round().clamp(-levels, levels) * scale
        else:
            q = torch.where(x >= 0, scale, -scale)
        err = ((q - x) ** 2).sum(dim=1, keepdim=True)
        if best is None:
            best, best_err = q, err
        else:
            take = err < best_err
            best, best_err = torch.where(take, q, best), torch.where(take, err, best_err)
    return best.flatten()[:flat.numel()].view_as(w).to(w.dtype)


def tensor_bits(n: int, bits: int, group: int = 256) -> int:
    return n * 16 if bits >= 16 else n * bits + 16 * math.ceil(n / group)


@torch.no_grad()
def quantize_model(model, bits: int, group: int = 256, embeddings: bool = False) -> dict:
    """Quantize a model in place. Returns the storage it would need, in bytes."""
    block = embed = 0
    for name, p in model.named_parameters():
        is_embed = name.startswith(EMBEDDINGS)
        b = bits if p.ndim >= 2 and (embeddings or not is_embed) else 16
        p.copy_(quantize_tensor(p, b, group))
        cost = tensor_bits(p.numel(), b, group)
        if is_embed:
            embed += cost
        else:
            block += cost
    return {'block_bytes': block / 8, 'embedding_bytes': embed / 8, 'total_bytes': (block + embed) / 8}


def run(args) -> list[dict]:
    rows = []
    with installed():
        for bits in args.bits:
            model = pg.load_model(args.checkpoint, 'cpu')
            size = quantize_model(model, bits, args.group, args.embeddings)
            counts = model.counts()
            with tempfile.TemporaryDirectory() as tmp:
                pg.save_model(model, Path(tmp) / 'q.pt')
                del model
                res = pg.evaluate_full(SimpleNamespace(
                    checkpoint=str(Path(tmp) / 'q.pt'), data=args.data, out=str(Path(tmp) / 'v.json'),
                    batch=args.batch, device=args.device, amp=args.amp, max_tokens=args.max_tokens))
            rows.append({'bits': bits, 'val_nll': res['val_nll'], 'tokens': res['tokens'], **size,
                         'stored_block_params': counts['stored_blocks'], 'stored_params': counts['stored'],
                         'dense_block_params': counts['dense_blocks']})
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--out', help='JSON output (default: <checkpoint dir>/quant.json)')
    p.add_argument('--bits', type=int, nargs='+', default=[16, 8, 6, 5, 4, 3, 2])
    p.add_argument('--group', type=int, default=256)
    p.add_argument('--embeddings', action='store_true', help='also quantize token and position embeddings')
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--device', default='auto')
    p.add_argument('--amp', choices=['auto', 'fp32', 'bf16', 'fp16'], default='auto')
    p.add_argument('--max-tokens', type=int, default=0)
    args = p.parse_args(argv)
    if any(b < 1 for b in args.bits) or args.group < 1:
        p.error('--bits and --group must be positive')
    result = {'checkpoint': str(args.checkpoint), 'group': args.group, 'embeddings': args.embeddings,
              'method': 'round-to-nearest, per-group scale with squared-error clip search, no calibration',
              'rows': run(args)}
    out = Path(args.out) if args.out else Path(args.checkpoint).parent / 'quant.json'
    out.write_text(json.dumps(result, indent=2))
    for r in result['rows']:
        print(f"{r['bits']:>2} bits  NLL {r['val_nll']:.4f}  block {r['block_bytes'] / 2**20:8.1f} MiB  "
              f"total {r['total_bytes'] / 2**20:8.1f} MiB")


if __name__ == '__main__':
    main()
