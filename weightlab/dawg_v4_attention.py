"""Optional direct tile-attention readout for Compact DAWG. No matrix decoder banks."""
import argparse
import math
import sys
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn

from . import dawg_v4 as base
from . import predict_gpt2 as pg

READOUTS = ('attention-pos', 'attention-no-pos', 'value-only')


@dataclass(frozen=True)
class Config(base.Config):
    readout: str = 'attention-pos'

    def validate(self):
        super().validate()
        if self.mode == 'dense':  # materialized export
            return self
        if self.readout not in READOUTS:
            raise ValueError('unknown attention readout')
        if (self.mode != 'latent' or self.seeds != 1 or self.history != 1 or self.conv_kernel
                or self.transition_norm or self.correction or self.nonlinear_decoder
                or self.decoder_residual != 'none' or self.decoder_mix != 'none'):
            raise ValueError('direct attention requires plain one-step latent recurrence')
        if self.width % self.tile or self.width < 2*self.tile or self.latent % 4:
            raise ValueError('need at least two whole tiles per row and code width divisible by four')
        return self


def positions(rows, tiles, d):
    """Fixed sinusoidal coordinates, half for the row and half for the tile column."""
    freq = torch.exp(-math.log(10000.) * torch.arange(d//4, dtype=torch.float32) / (d//4))

    def encode(count):
        phase = torch.arange(count)[:, None] * freq
        return torch.cat([phase.sin(), phase.cos()], dim=-1)

    return torch.cat([encode(rows)[:, None].expand(-1, tiles, -1),
                      encode(tiles)[None].expand(rows, -1, -1)], dim=-1)


class AttentionMatrix(nn.Module):
    """Keep the original latent trajectory and adapters. Replace only the readout."""

    def __init__(self, source, c):
        super().__init__()
        self.c, self.shape, self.scale = c, source.shape, source.scale
        self.seed, self.transition = source.seed, source.transition
        if hasattr(source, 'low_rank_u'):
            self.low_rank_u, self.low_rank_v = source.low_rank_u, source.low_rank_v
            self.lora_scale = source.lora_scale
        rows, cols = self.shape
        self.tiles = cols // c.tile
        pos = None if c.readout == 'attention-no-pos' else positions(rows, self.tiles, c.latent)
        self.register_buffer('pos', pos, persistent=False)
        # V first so the identity-attention control can share its initialization.
        dim = c.tile if c.readout == 'value-only' else c.tile + 2*c.latent
        # Draw the same full tensor in every arm, then keep only V in the control.
        initial = torch.randn(c.tile + 2*c.latent, c.latent) * c.latent**-0.5
        with torch.random.fork_rng(devices=[]):
            self.decoder = nn.Linear(c.latent, dim, bias=False)
        with torch.no_grad():
            self.decoder.weight.copy_(initial[:dim])

    def decode(self, z):
        c = self.c
        x = z.view(self.shape[0], self.tiles, c.latent)
        if self.pos is not None:
            x = x + self.pos
        projected = self.decoder(x)
        if c.readout == 'value-only':
            return projected
        v, q, k = projected.split([c.tile, c.latent, c.latent], dim=-1)
        # Each output row is an independent batch. V already has tile width.
        scores = torch.bmm(q, k.transpose(1, 2)) * (c.latent**-0.5)
        weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)
        return torch.bmm(weights, v)

    def forward(self, layer, history):
        if layer == 0:
            z = self.seed[0]
        else:
            last = history[-1]
            inputs = last
            if self.c.depth_key:
                key = last.new_full((last.shape[0], 1), layer / (self.c.layers - 1))
                inputs = torch.cat([last, key], dim=-1)
            z = last + self.transition(inputs)
        matrix = self.decode(z).reshape(self.shape)
        if hasattr(self, 'low_rank_u'):
            matrix = matrix + self.lora_scale * (self.low_rank_u[layer] @ self.low_rank_v[layer].T)
        return matrix * self.scale, z


class GPT(base.GPT):
    def __init__(self, c):
        super().__init__(c)
        if c.mode == 'dense':
            return
        # Construct the standard model first to pair all common initial tensors.
        for name, src in self.generators.items():
            if pg.is_matrix(src.shape):
                self.generators[name] = AttentionMatrix(src, c)


@contextmanager
def installed(readout='attention-pos'):
    # The existing wrapper restores the trainer classes even on exceptions.
    with base.installed():
        pg.Config = lambda **kw: Config(**{'readout': readout, **kw})
        pg.GPT = GPT
        yield


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog='python -m weightlab.dawg_v4_attention', add_help=False, allow_abbrev=False)
    parser.add_argument('--readout', choices=READOUTS, default='attention-pos',
                        help='cross-tile attention readout mode')
    if '-h' in raw or '--help' in raw:
        parser.print_help()
        print()
    opts, rest = parser.parse_known_args(argv)
    old = sys.argv
    try:
        sys.argv = [old[0], *rest]
        with installed(opts.readout):
            pg.main()
    finally:
        sys.argv = old


if __name__ == '__main__':
    main()
