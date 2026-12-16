"""Direct, position-free tile attention with a value skip and a per-tile residual MLP."""
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from . import dawg_v4 as base
from . import dawg_v4_attention as direct
from . import predict_gpt2 as pg


@dataclass(frozen=True)
class Config(direct.Config):
    readout: str = 'attention-no-pos'
    tile_mlp_hidden: int = 32

    def validate(self):
        super().validate()
        if self.readout != 'attention-no-pos' or self.tile_mlp_hidden < 1:
            raise ValueError('Require position-free attention and positive tile MLP width')
        return self


class AttentionMLPMatrix(direct.AttentionMatrix):
    """Only the matrix readout changes. The inherited forward passes z to the next layer."""

    def decode(self, z):
        c = self.c
        x = z.view(self.shape[0], self.tiles, c.latent)
        v, q, k = self.decoder(x).split([c.tile, c.latent, c.latent], dim=-1)
        scores = torch.bmm(q, k.transpose(1, 2)) * (c.latent ** -0.5)
        weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)
        # V projects each code to tile width, so it can bypass attention directly.
        return self.tile_mlp(v + torch.bmm(weights, v))


class GPT(base.GPT):
    def __init__(self, c):
        super().__init__(c)
        if c.mode == 'dense':
            return
        for name, src in self.generators.items():
            if pg.is_matrix(src.shape):
                self.generators[name] = AttentionMLPMatrix(src, c)
        # Draw every Q/K/V first to preserve the direct-attention initialization.
        for g in self.generators.values():
            if isinstance(g, AttentionMLPMatrix):
                g.tile_mlp = base.DecoderMixer('local-mlp', c.tile, g.tiles, c.tile_mlp_hidden)

    def counts(self):
        counts = super().counts()
        if self.c.mode != 'dense':
            extra = sum(p.numel() for g in self.generators.values()
                        if isinstance(g, AttentionMLPMatrix) for p in g.tile_mlp.parameters())
            counts['tile_mlp_parameters'] = extra
            counts['decoder_parameters'] += extra
        return counts


@contextmanager
def installed():
    with base.installed():
        pg.Config, pg.GPT = Config, GPT
        yield


if __name__ == '__main__':
    with installed():
        pg.main()
