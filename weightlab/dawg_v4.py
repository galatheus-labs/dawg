"""DAWG v4 decoder experiments. Use train, evaluate or export as in predict_gpt2."""
import argparse
import sys
from contextlib import contextmanager
from dataclasses import dataclass

from torch import nn

from . import predict_gpt2 as pg

DECODER_MIXES = ('none', 'local-mlp', 'row-attn')


@dataclass(frozen=True)
class Config(pg.Config):
    decoder_mix: str = 'none'
    decoder_hidden: int = 0
    decoder_depth: int = 1

    def validate(self):
        super().validate()
        if self.decoder_mix not in DECODER_MIXES:
            raise ValueError(f'decoder_mix must be one of {DECODER_MIXES}')
        if self.decoder_hidden < 0 or self.decoder_depth < 1:
            raise ValueError('decoder_hidden must be nonnegative and decoder_depth positive')
        if self.decoder_mix != 'local-mlp' and (self.decoder_hidden or self.decoder_depth != 1):
            raise ValueError('decoder depth and width require local-mlp')
        if self.decoder_mix != 'none' and self.mode != 'dense':
            if self.mode != 'latent' or self.conv_kernel or self.width % self.tile or self.width < 2*self.tile:
                raise ValueError('decoder mixing requires latent mode, no convolution and at least two whole tiles per row')
        return self


class DecoderMixer(nn.Module):
    """One zero-initialized residual branch per matrix, shared across depth."""

    def __init__(self, kind, d, tiles_per_row, hidden=0, depth=1):
        super().__init__()
        self.tiles_per_row = tiles_per_row
        self.attend = kind == 'row-attn'
        # Q, K, V and output cost 4d². The local control costs 2d² + 2d².
        hidden = hidden or 2*d
        self.project = nn.Linear(d, 3*d if self.attend else hidden, bias=False)
        self.hidden = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(depth-1))
        self.out = nn.Linear(d if self.attend else hidden, d, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, z):
        h = self.project(z)
        if self.attend:
            # Each row is a batch item. Never materialize a matrix-wide attention map.
            q, k, v = h.view(-1, 1, self.tiles_per_row, h.size(-1)).chunk(3, dim=-1)
            h = nn.functional.scaled_dot_product_attention(q, k, v).reshape_as(z)
        else:
            h = nn.functional.gelu(h)
            for layer in self.hidden:
                h = nn.functional.gelu(layer(h))
        return z + self.out(h)


class TensorGenerator(pg.TensorGenerator):
    def decoder_input(self, z):
        return self.decoder_mixer(z) if hasattr(self, 'decoder_mixer') else z


class GPT(pg.GPT):
    def __init__(self, c):
        super().__init__(c)
        if c.mode in ('dense', 'tied'):
            return
        # Construct last so all existing parameters have identical initialization
        # across arms for a given training seed. Use the decoder optimizer group.
        if getattr(c, 'decoder_mix', 'none') != 'none':
            for g in self.generators.values():
                if pg.is_matrix(g.shape):
                    g.decoder_mixer = DecoderMixer(c.decoder_mix, c.latent, g.shape[1] // c.tile,
                                                   c.decoder_hidden, c.decoder_depth)

    def counts(self):
        result = super().counts()
        if self.c.mode not in ('dense', 'tied'):
            if getattr(self.c, 'decoder_mix', 'none') != 'none':
                extra = sum(p.numel() for g in self.generators.values() if hasattr(g, 'decoder_mixer')
                            for p in g.decoder_mixer.parameters())
                result['decoder_mixer_parameters'] = extra
                result['decoder_parameters'] += extra
        return result


# The first pilot used the original training wrapper with these options disabled.
# Accept only the exact defaults when reloading those checkpoints.
PILOT_DEFAULTS = dict(transition_mode='recurrent', generator_fp32=False, tile_attn_dim=64,
                      tile_attn_heads=4, tile_attn_inducing=64, adapter_share='none', kv_slots=256,
                      share_pattern='none', share_unique=0, seed_mode='table', weight_norm=False,
                      identity_dim=64, identity_hidden=512)


@contextmanager
def installed(**options):
    def config(**kw):
        for key, expected in PILOT_DEFAULTS.items():
            if kw.pop(key, expected) != expected:
                raise ValueError(f'Unsupported checkpoint option {key}')
        return Config(**{**options, **kw})

    saved = pg.Config, pg.TensorGenerator, pg.GPT
    pg.Config, pg.TensorGenerator, pg.GPT = config, TensorGenerator, GPT
    try:
        yield
    finally:
        pg.Config, pg.TensorGenerator, pg.GPT = saved


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog='python -m weightlab.dawg_v4', add_help=False, allow_abbrev=False)
    parser.add_argument('--decoder-mix', choices=DECODER_MIXES, default='none',
                        help='pre-bank matrix code mixer (none, local-mlp, row-attn)')
    parser.add_argument('--decoder-hidden', type=int, default=0,
                        help='local-mlp hidden width (32 in paper; 0 defaults to 2*d)')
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
