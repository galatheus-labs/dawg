"""Tied token tables and optional positional tables generated from learned codes."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
import math
import sys

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from . import dawg_v4 as base
from . import predict_gpt2 as pg


@dataclass(frozen=True)
class Config(base.Config):
    token_mode: str = 'stored'
    token_values: int = 0
    position_values: int = 0

    def validate(self):
        super().validate()
        if self.token_mode not in ('stored', 'factor', 'tile'):
            raise ValueError('Unknown token embedding mode')
        if self.token_mode == 'stored':
            if self.token_values:
                raise ValueError('Stored token embeddings require zero code values')
        elif not 0 < self.token_values < self.width:
            raise ValueError('Token codes must be shorter than the embedding')
        if not 0 <= self.position_values < self.width:
            raise ValueError('Invalid position code size')
        if self.token_mode == 'tile' or self.position_values:
            tiles = self.width // self.tile
            if self.width % self.tile or tiles % self.decoder_banks:
                raise ValueError('Every row must have whole, balanced decoder banks')
            if self.position_values % tiles or (self.token_mode == 'tile' and self.token_values % tiles):
                raise ValueError('Each tile needs an equal number of code values')
        return self


class CodeTable(nn.Module):
    """One code per row for factorization, or one code per 64-column tile for DAWG."""
    def __init__(self, original, mode, values, c, offset):
        super().__init__()
        rows, self.width = original.weight.shape
        # Use identical learned starting coordinates for the two compressed arms.
        self.codes = nn.Parameter(original.weight.detach()[:, :values].clone())
        self.mode = mode
        # Isolate CPU initialization from block count and from the other table.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed((torch.initial_seed()+offset) % (2**63))
            if mode == 'factor':
                self.project = nn.Linear(values, self.width, bias=False)
                nn.init.normal_(self.project.weight, std=1/math.sqrt(values))
            elif mode == 'tile':
                tiles = self.width // c.tile
                self.d = values // tiles
                self.mix = base.DecoderMixer('local-mlp', self.d, tiles, hidden=32)
                self.banks = nn.Parameter(torch.empty(c.decoder_banks, c.tile, self.d))
                nn.init.normal_(self.banks, std=1/math.sqrt(self.d))
                idx = pg.compute_bank_indices(rows*tiles, c.tile, (rows,self.width), c.decoder_banks)
                order = torch.argsort(idx, stable=True)
                self.register_buffer('order', order, persistent=False)
                self.register_buffer('inverse', order.argsort(), persistent=False)
            else:
                raise ValueError(mode)

    @property
    def weight(self):
        # Generate once in parameter precision. Ordinary token lookup uses FP32
        # in the BF16 training recipe, while the logits projection autocasts.
        with torch.autocast(device_type=self.codes.device.type, enabled=False):
            if self.mode == 'factor':
                return self.project(self.codes)
            z = self.mix(self.codes.reshape(-1, self.d)/.02)
            z = z.index_select(0, self.order).view(len(self.banks), -1, self.d)
            tiles = torch.bmm(z, self.banks.transpose(1, 2)).flatten(0, 1)
            return .02 * tiles.index_select(0, self.inverse).reshape(-1, self.width)

    def forward(self, ids):
        return F.embedding(ids, self.weight)


class GPT(base.GPT):
    def __init__(self, c):
        # Replace tables after the reference initialization to leave every
        # block, adapter and transition bit-identical within a seed and backbone.
        super().__init__(c)
        if c.token_mode != 'stored':
            self.tokens = CodeTable(self.tokens, c.token_mode, c.token_values, c, 11003)
        if c.position_values:
            self.positions = CodeTable(self.positions, 'tile', c.position_values, c, 22003)

    def forward(self, ids, ablation='full'):
        if ablation not in ('full','last-only','zero','reverse-older'):
            raise ValueError('unknown history ablation')
        if ids.ndim != 2 or ids.shape[1] > self.c.context:
            raise ValueError('expected [batch, time] within context limit')
        table = self.tokens.weight
        x = F.embedding(ids, table) + self.positions(torch.arange(ids.shape[1], device=ids.device))
        history = ()
        for i in range(self.c.layers):
            step = partial(self.step, idx=i, ablation=ablation)
            if self.c.checkpoint_blocks and self.training and torch.is_grad_enabled():
                x, history = checkpoint(step, x, history, use_reentrant=False)
            else:
                x, history = step(x, history)
        return F.linear(self.final_norm(x), table)

    def counts(self):
        counts = super().counts()
        for label, module in [('token',self.tokens), ('position',self.positions)]:
            counts[label+'_parameters'] = sum(p.numel() for p in module.parameters())
        c = self.c
        # Hold the full, uncompressed denominator fixed across all arms.
        dense = counts['dense_blocks']+(c.vocab+c.context+2)*c.width
        counts.update(dense_equivalent=dense, total_parameter_ratio=dense/counts['stored'])
        return counts

    @torch.no_grad()
    def materialize(self):
        c = replace(self.c, mode='dense', low_rank=0, attn_low_rank=-1, qkv_low_rank=-1,
                    mlp_low_rank=-1, correction=0, decoder_residual='none', decoder_mix='none',
                    decoder_hidden=0, decoder_depth=1, checkpoint_blocks=False,
                    token_mode='stored', token_values=0, position_values=0)
        dense = GPT(c).to(self.final_norm.weight)
        dense.tokens.weight.copy_(self.tokens.weight)
        dense.positions.weight.copy_(self.positions.weight)
        dense.final_norm.load_state_dict(self.final_norm.state_dict())
        history = ()
        for i, block in enumerate(dense.blocks):
            weights, history = self.layer(i, history)
            for name, tensor in weights.items():
                block[name].copy_(tensor)
        return dense


@contextmanager
def installed(**options):
    with base.installed():
        pg.Config = lambda **kw: Config(**{**options, **kw})
        pg.GPT = GPT
        yield


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog='python -m weightlab.dawg_v4_embeddings', add_help=False, allow_abbrev=False)
    parser.add_argument('--token-mode', choices=('stored','factor','tile'), default='stored',
                        help='token table representation (stored, factor, tile)')
    parser.add_argument('--token-values', type=int, default=0,
                        help='learned values per vocabulary row when token-mode != stored (e.g. 512)')
    parser.add_argument('--position-values', type=int, default=0,
                        help='learned values per generated position row (0 = stored table, 256 in paper)')
    parser.add_argument('--decoder-mix', choices=base.DECODER_MIXES, default='none',
                        help='pre-bank matrix code mixer (none, local-mlp, row-attn)')
    parser.add_argument('--decoder-hidden', type=int, default=0,
                        help='local-mlp hidden width (32 in paper)')
    parser.add_argument('--decoder-depth', type=int, default=1,
                        help='number of hidden layers in local-mlp (default: 1)')
    if '-h' in raw or '--help' in raw:
        parser.print_help()
        print()
    options, rest = parser.parse_known_args(argv)
    saved = sys.argv
    try:
        sys.argv = [saved[0], *rest]
        with installed(**vars(options)):
            pg.main()
    finally:
        sys.argv = saved


if __name__ == '__main__':
    main()
