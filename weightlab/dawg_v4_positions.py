"""Position ablations on continuous DAWG tile codes, before the Q/K/V projection."""
import argparse
import json
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from . import dawg_v4 as base, dawg_v4_attention as direct, predict_gpt2 as pg

MODES = ('learned', 'gated-fixed', 'gated-learned')


@dataclass(frozen=True)
class Config(direct.Config):
    position_mode: str = 'learned'

    def validate(self):
        super().validate()
        if self.readout != 'attention-pos' or self.position_mode not in MODES:
            raise ValueError('Position experiments require direct attention with a position mode')
        return self


class PositionMatrix(direct.AttentionMatrix):
    """One row table, one tile-column table and an optional scalar gate per family."""

    def __init__(self, source, c):
        super().__init__(source, c)
        # Factor the original sinusoid without drawing any new random numbers.
        half = c.latent // 2
        row = self.pos[:, 0, :half].clone()
        column = self.pos[0, :, half:].clone()
        self.pos = None  # super().decode must not add the original sinusoid again
        if c.position_mode == 'gated-fixed':
            self.register_buffer('row_pos', row, persistent=False)
            self.register_buffer('column_pos', column, persistent=False)
        else:
            self.row_pos = nn.Parameter(row)
            self.column_pos = nn.Parameter(column)
        if c.position_mode == 'learned':
            self.register_buffer('alpha', torch.ones(()), persistent=False)
        else:
            self.alpha = nn.Parameter(torch.zeros(()))

    def coordinates(self):
        return torch.cat((self.row_pos[:, None].expand(-1, self.tiles, -1),
                          self.column_pos[None].expand(self.shape[0], -1, -1)), dim=-1)

    def decode(self, z):
        # Only the readout sees positions. The recurrent state remains z.
        return super().decode(z + self.alpha * self.coordinates().reshape_as(z))

    @torch.no_grad()
    def statistics(self):
        # RMS across all tile positions, with equal numbers of row and column features.
        rms = ((self.row_pos.square().mean() + self.column_pos.square().mean()) / 2).sqrt()
        alpha = self.alpha.item()
        return dict(alpha=alpha, position_rms=rms.item(), offset_rms=abs(alpha)*rms.item())


class GPT(base.GPT):
    def __init__(self, c):
        super().__init__(c)
        if c.mode != 'dense':
            for name, src in self.generators.items():
                if pg.is_matrix(src.shape):
                    self.generators[name] = PositionMatrix(src, c)

    def counts(self):
        counts = super().counts()
        if self.c.mode != 'dense':
            matrices = [g for g in self.generators.values() if isinstance(g, PositionMatrix)]
            positions = sum(t.numel() for g in matrices for t in (g.row_pos, g.column_pos)
                            if t.requires_grad)
            gates = sum(g.alpha.numel() for g in matrices if g.alpha.requires_grad)
            counts.update(position_parameters=positions, gate_parameters=gates)
            # The base count already includes every trainable parameter in stored_blocks.
            counts['decoder_parameters'] += positions + gates
        return counts


@contextmanager
def installed(position_mode='learned'):
    with base.installed():
        evaluate = pg.evaluate

        def record(model, data, args, device, amp, ablation='full'):
            nll = evaluate(model, data, args, device, amp, ablation)
            if ablation == 'full':
                stats = {k:g.statistics() for k,g in model.generators.items() if isinstance(g, PositionMatrix)}
                with (Path(args.out)/'positions.jsonl').open('a') as log:
                    log.write(json.dumps(dict(val_nll=nll, matrices=stats), allow_nan=False)+'\n')
            return nll

        pg.Config = lambda **kw: Config(**{'position_mode': position_mode, **kw})
        pg.GPT, pg.evaluate = GPT, record
        try:
            yield
        finally:
            pg.evaluate = evaluate


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog='python -m weightlab.dawg_v4_positions', add_help=False, allow_abbrev=False)
    parser.add_argument('--position-mode', choices=MODES, default='learned',
                        help='tile coordinate position mode')
    if '-h' in raw or '--help' in raw:
        parser.print_help()
        print()
    options, rest = parser.parse_known_args(argv)
    saved = sys.argv
    try:
        sys.argv = [saved[0], *rest]
        with installed(options.position_mode):
            pg.main()
    finally:
        sys.argv = saved


if __name__ == '__main__':
    main()
