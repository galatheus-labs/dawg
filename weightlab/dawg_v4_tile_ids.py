"""Discrete matrix tile IDs for the direct DAWG attention experiment."""
import argparse
import json
import sys
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import dawg_v4_attention as direct, predict_gpt2 as pg


@dataclass(frozen=True)
class Config(direct.Config):
    assignment: str = 'learned'
    packed: bool = False

    def validate(self):
        super().validate()
        if self.assignment not in ('fixed', 'learned'):
            raise ValueError('Unknown tile assignment')
        return self


VOCAB = 4096


def pack(ids):
    """Pack two 12-bit IDs in three bytes, low bits first."""
    ids = ids.flatten().long()
    if ((ids < 0) | (ids >= VOCAB)).any():
        raise ValueError('Tile ID outside 12-bit range')
    a, b = F.pad(ids, (0, ids.numel() % 2)).view(-1, 2).unbind(1)
    return torch.stack((a & 255, (a >> 8) | ((b & 15) << 4), b >> 4), 1).byte().flatten()[:(3*len(ids)+1)//2]


def unpack(data, length):
    a, b, c = F.pad(data.long(), (0, length % 2)).view(-1, 3).unbind(1)
    return torch.stack((a | ((b & 15) << 8), (b >> 4) | (c << 4)), 1).flatten()[:length]


@torch.no_grad()
def nearest(z, book):
    """Hard cosine lookup. Limit temporary scores to 4096 x 4096."""
    with torch.autocast(device_type=z.device.type, enabled=False):
        keys = F.normalize(book.float()).T
        return torch.cat([(part @ keys).argmax(1) for part in z.float().split(4096)])


class Lookup(nn.Module):
    def __init__(self, z, table, owner, c):
        super().__init__()
        self.length = len(z)
        # Register the shared module exactly once in the generator optimizer group.
        if owner:
            self.table = table
        else:
            object.__setattr__(self, 'table', table)
        self.owner = owner
        self.register_parameter('proxy', None)
        if c.packed:
            self.register_buffer('packed_ids', torch.empty((3*self.length+1)//2, dtype=torch.uint8))
        else:
            self.register_buffer('initial', nearest(z, table.weight), persistent=False)
            if c.assignment == 'learned':
                self.proxy = nn.Parameter(z.detach())

    def numel(self):
        return self.table.weight.numel() if self.owner else 0

    def ids(self):
        if hasattr(self, 'packed_ids'):
            return unpack(self.packed_ids, self.length)
        if self.proxy is None:
            return self.initial
        return nearest(self.proxy, self.table.weight)

    def __getitem__(self, layer):
        if layer != 0:
            raise IndexError('Only the initial state uses discrete IDs')
        z = self.table(self.ids())
        if self.proxy is not None and torch.is_grad_enabled():
            # Straight-through gradient for assignments. The forward pass uses only table rows.
            z = z + (self.proxy - self.proxy.detach())
        return z


class GPT(direct.GPT):
    def __init__(self, c):
        super().__init__(c)
        if c.mode == 'dense':
            return
        table = nn.Embedding(VOCAB, c.latent)
        for i, g in enumerate(self.matrices().values()):
            z = g.seed[0]
            del g.seed
            g.seed = Lookup(z, table, i == 0, c)

    def matrices(self):
        return {k: g for k, g in self.generators.items() if isinstance(g, direct.AttentionMatrix)}

    def counts(self):
        result = super().counts()
        if self.c.mode == 'dense':
            return result
        seeds = [g.seed for g in self.matrices().values()]
        proxies = sum(s.proxy.numel() for s in seeds if s.proxy is not None)
        id_bytes = sum((3*s.length+1)//2 for s in seeds)
        for key in ('stored', 'stored_blocks', 'generator_parameters'):
            result[key] -= proxies
        # Parameter ratios count floats only. Payload ratios include deployed IDs.
        size = seeds[0].table.weight.element_size()
        for prefix, dense, stored in [('block', 'dense_blocks', 'stored_blocks'),
                                      ('total', 'dense_equivalent', 'stored')]:
            result[prefix+'_parameter_ratio'] = result[dense]/result[stored]
            nbytes = result[stored]*size + id_bytes
            result[prefix+'_payload_bytes'] = nbytes
            result[prefix+'_payload_ratio'] = result[dense]*size / nbytes
        result.update(raw_parameter_bytes=result['stored']*size, training_only_parameters=proxies,
                      id_bytes=id_bytes, table_bytes=VOCAB*self.c.latent*size,
                      initial_state_bytes=result['seed_parameters']*size + id_bytes)
        return result


@torch.no_grad()
def save_model(model, path):
    state, c = model.state_dict(), model.c
    if c.mode != 'dense' and not c.packed:
        assignments, initial = [], []
        for name, g in model.matrices().items():
            key = 'generators.' + name + '.seed.'
            ids = g.seed.ids().cpu()
            state.pop(key+'proxy', None)
            state[key+'packed_ids'] = pack(ids)
            if not torch.equal(unpack(state[key+'packed_ids'], len(ids)), ids):
                raise RuntimeError('Tile ID packing failed')
            assignments.append(ids)
            initial.append(g.seed.initial.cpu())
        c = replace(c, packed=True)
        if Path(path).name == 'final.pt':
            ids = torch.cat(assignments)
            p = torch.bincount(ids, minlength=VOCAB).double()/len(ids)
            stats = dict(positions=len(ids), active=int((p>0).sum()),
                         effective=float(torch.exp(-torch.special.xlogy(p,p).sum())),
                         changed_fraction=float((ids != torch.cat(initial)).double().mean()))
            Path(path).with_name('tile_stats.json').write_text(json.dumps(stats, indent=2)+'\n')
    torch.save(dict(config=asdict(c), model=state), path)


@contextmanager
def installed(**defaults):
    with direct.installed():
        old = pg.save_model
        pg.Config = lambda **kw: Config(**{**defaults, **kw})
        pg.GPT, pg.save_model = GPT, save_model
        try:
            yield
        finally:
            pg.save_model = old


def main():
    raw = list(sys.argv[1:])
    parser = argparse.ArgumentParser(prog='python -m weightlab.dawg_v4_tile_ids', add_help=False, allow_abbrev=False)
    parser.add_argument('--readout', choices=direct.READOUTS, default='attention-pos',
                        help='direct tile-attention readout mode')
    parser.add_argument('--assignment', choices=('fixed', 'learned'), default='learned',
                        help='discrete tile ID assignment mode')
    if '-h' in raw or '--help' in raw:
        parser.print_help()
        print()
    opts, rest = parser.parse_known_args()
    old = sys.argv
    try:
        sys.argv = [old[0], *rest]
        with installed(**vars(opts)):
            pg.main()
    finally:
        sys.argv = old


if __name__ == '__main__':
    main()
