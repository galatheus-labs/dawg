"""Extension controls for `weightlab.predict_gpt2`, without editing that module.

Adds two switches that the original trainer does not have, so the claims in the
paper can be tested directly:

  --transition-mode recurrent   z_l = z_{l-1} + f(z_{l-1}, k_l)   (original behaviour)
  --transition-mode none        z_l = z_0                          (factorized tied block;
                                                                    no transition network)
  --transition-mode direct      z_l = z_0 + f(z_0, k_l)            (depth-conditioned
                                                                    hypernetwork, no recurrence)
  --transition-mode attn        m = z_{l-1} + A(z_{l-1}, k_l);  z_l = m + f(m, k_l)
                                Tile attention: before the per-tile update, every tile of a
                                matrix reads a summary of all other tiles of that matrix.
                                A is shared across depth and zero-initialised, so training
                                starts exactly at the recurrent model. Options:
                                --tile-attn-dim 64 --tile-attn-heads 4 --tile-attn-inducing 64
  --transition-mode xattn       As attn, and the matrices of a layer also see each other:
                                the per-matrix summaries (query/key/value, attention
                                output, MLP up, MLP down) attend to one another, and every
                                tile then reads from all of them.
  --transition-mode dattn       Attention over depth: before its update, each tile attends
                                to its own codes at all earlier layers (not only the last).
  --transition-mode xdattn      xattn and dattn together.
  --transition-mode kv          z_l = z_{l-1} + sum_i a_i v_i,  a = softmax(q(z_{l-1}, k_l) . K)
                                Key-value memory in place of the per-tile network: the
                                previous layer's code (with the depth key) is the query,
                                matched against --kv-slots learned keys; the update is the
                                attention-weighted mix of the stored values.
  --transition-mode inject      z_l = z_{l-1} + f(z_0, z_{l-1}, k_l)
                                The stored seed codes are fed to every update, not only the
                                first (input injection, as in deep equilibrium models), so
                                the chain cannot forget where it started. Needs --history 2.
  --weight-norm                 Every generated matrix is rescaled to a fixed root-mean-square
                                size (its initialization scale) times a learned per-layer
                                gain: W_l <- s * exp(g_l) * W_l / rms(W_l). Codes, decoders
                                and adapters can then grow without the weights growing,
                                which is what sent stronger transitions non-finite in half
                                precision. Adds one scalar per matrix per layer.
  --seed-mode identity  --identity-dim E  --identity-hidden H
                                The seed codes are not stored per tile. Every output unit
                                of a matrix and every 64-wide run of its input channels has
                                a learned identity vector, and a tile's seed code is a small
                                network applied to the pair: z_0[i, j] = g(r_i, c_j). The
                                identities of the residual stream are shared by the matrices
                                that write to it (attn_w, down_w) and by those that read
                                from it (qkv_w, up_w). Stored seed size falls from
                                tiles x d to (rows + columns/64) x E.
  --share-pattern sequence|cycle|sandwich  --share-unique M      (with --mode dense)
                                Partial-sharing baselines: M stored dense layers reused
                                across depth. sequence = consecutive layers share (AABB),
                                cycle = the block of M repeats (ABAB), sandwich = first
                                and last layers have their own weights and all middle
                                layers share one (M is 3).
  --adapter-share diag|full|gendiag
                                Replace the per-layer low-rank adapters U_l V_l^T by one
                                shared basis and a small per-layer core, U C_l V^T:
                                diag = stored per-layer scales (r numbers per layer),
                                full = stored r x r core per layer,
                                gendiag = scales computed from the depth key (nothing
                                stored per layer). Rank flags keep their meaning.
  --generator-fp32              run weight generation outside autocast, so generated
                                weights are computed in FP32 and only the transformer
                                block itself runs in half precision

Usage is identical to the original CLI, with the extra flags accepted anywhere:

  python -m weightlab.dawg_ext train --transition-mode none ... (all predict_gpt2 flags)
  python -m weightlab.dawg_ext evaluate --checkpoint ... --data ...
  python -m weightlab.dawg_ext export --checkpoint ... --out ...

Checkpoints written here store the two extra config fields, so they must be loaded
through this module (or inside `with installed():`). Checkpoints from the original
trainer load here unchanged and behave exactly as before.
"""
from __future__ import annotations

import argparse
import math
import sys
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn

from . import predict_gpt2 as pg

TRANSITION_MODES = ('recurrent', 'none', 'direct', 'attn', 'xattn', 'dattn', 'xdattn', 'kv', 'inject')
SHARE_PATTERNS = ('none', 'sequence', 'cycle', 'sandwich')


def shared_index(pattern: str, unique: int, layers: int, idx: int) -> int:
    """Which stored layer serves depth `idx` under a partial-sharing pattern."""
    if pattern == 'sequence':
        return idx * unique // layers
    if pattern == 'cycle':
        return idx % unique
    if pattern == 'sandwich':
        return 0 if idx == 0 else (2 if idx == layers - 1 else 1)
    return idx
TILE_MODES = ('attn', 'xattn', 'xdattn')      # modes with attention across tiles
CROSS_MODES = ('xattn', 'xdattn')             # ... and across matrix families
DEPTH_MODES = ('dattn', 'xdattn')             # modes with attention over earlier layers
ATTN_MODES = TILE_MODES + ('dattn',)
ADAPTER_SHARES = ('none', 'diag', 'full', 'gendiag')
PAST = '_past'                                # key under which earlier codes travel in the history
POS_FREQS = 8


@dataclass(frozen=True)
class ExtConfig(pg.Config):
    transition_mode: str = 'recurrent'
    generator_fp32: bool = False
    tile_attn_dim: int = 64
    tile_attn_heads: int = 4
    tile_attn_inducing: int = 64
    adapter_share: str = 'none'
    kv_slots: int = 256
    share_pattern: str = 'none'
    share_unique: int = 0
    seed_mode: str = 'table'
    weight_norm: bool = False
    identity_dim: int = 64
    identity_hidden: int = 512

    def validate(self):
        super().validate()
        if self.seed_mode not in ('table', 'identity'):
            raise ValueError("seed_mode must be 'table' or 'identity'")
        if self.seed_mode == 'identity' and self.mode not in ('dense', 'tied'):
            if self.mode != 'latent' or self.seeds != 1 or self.width % self.tile:
                raise ValueError('seed_mode identity requires --mode latent --seeds 1 and width divisible by the tile')
            if self.identity_dim < 1 or self.identity_hidden < 1:
                raise ValueError('identity_dim and identity_hidden must be positive')
        if self.share_pattern not in SHARE_PATTERNS:
            raise ValueError(f'share_pattern must be one of {SHARE_PATTERNS}')
        if self.share_pattern != 'none':
            if self.mode != 'dense':
                raise ValueError('share_pattern requires --mode dense')
            want = 3 if self.share_pattern == 'sandwich' else self.share_unique
            if self.share_unique != want or not 1 <= want <= self.layers:
                raise ValueError('share_unique must be in [1, layers] (and 3 for sandwich)')
        if self.transition_mode == 'inject' and self.mode not in ('dense', 'tied'):
            if self.mode != 'latent' or self.history != 2 or self.seeds != 1:
                raise ValueError('transition_mode inject requires --mode latent --history 2 --seeds 1')
            if self.conv_kernel or self.transition_norm or self.correction:
                raise ValueError('transition_mode inject excludes conv, transition norm and corrections')
            return self
        if self.adapter_share not in ADAPTER_SHARES:
            raise ValueError(f'adapter_share must be one of {ADAPTER_SHARES}')
        if self.adapter_share != 'none' and self.mode not in ('dense', 'tied', 'latent'):
            raise ValueError('adapter_share requires --mode latent')
        if self.transition_mode not in TRANSITION_MODES:
            raise ValueError(f'transition_mode must be one of {TRANSITION_MODES}')
        # Dense/tied configs (including the one materialize() builds) ignore these fields.
        if self.transition_mode != 'recurrent' and self.mode not in ('dense', 'tied'):
            if self.mode != 'latent':
                raise ValueError('transition_mode none/direct/attn requires --mode latent')
            if self.history != 1 or self.seeds != 1:
                raise ValueError('transition_mode none/direct/attn requires --history 1 --seeds 1')
            if self.conv_kernel or self.transition_norm or self.correction:
                raise ValueError('transition_mode none/direct/attn excludes conv, transition norm and corrections')
            if self.transition_mode in ATTN_MODES:
                if min(self.tile_attn_dim, self.tile_attn_heads, self.tile_attn_inducing) < 1:
                    raise ValueError('tile attention sizes must be positive')
                if self.tile_attn_dim % self.tile_attn_heads:
                    raise ValueError('tile_attn_dim must be divisible by tile_attn_heads')
            if self.transition_mode == 'kv' and (self.kv_slots < 1 or self.tile_attn_dim < 1):
                raise ValueError('kv_slots and tile_attn_dim must be positive')
            if self.transition_mode == 'kv' and not self.depth_key:
                raise ValueError('transition_mode kv requires --depth-key (the query must know the layer)')
            if self.transition_mode == 'direct' and not self.depth_key:
                raise ValueError('transition_mode direct requires --depth-key (otherwise all layers are identical)')
        return self


class _ZeroDelta(nn.Module):
    """Parameter-free stand-in for the transition network: returns a zero update."""
    def __init__(self, latent: int):
        super().__init__()
        self.latent = latent

    def forward(self, h):
        return h.new_zeros(*h.shape[:-1], self.latent)


def tile_positions(blocks: int, tile: int, shape) -> torch.Tensor:
    """Fixed Fourier features of each tile's (row, column) position in its matrix.

    Tiles are consecutive runs of `tile` entries in row-major order. The features are
    computed, not learned, so they add nothing to the stored model.
    """
    start = torch.arange(blocks, dtype=torch.float64) * tile
    rows, cols = shape
    row = torch.div(start, cols, rounding_mode='floor') / max(1, rows - 1)
    col = torch.remainder(start, cols) / cols
    freqs = math.pi * 2.0 ** torch.arange(POS_FREQS, dtype=torch.float64)
    ang = torch.stack((row, col), dim=-1)[..., None] * freqs          # [blocks, 2, F]
    return torch.cat((ang.sin(), ang.cos()), dim=-1).reshape(blocks, -1).float()


class TileMixer(nn.Module):
    """Attention across the tiles of one matrix, linear in the number of tiles.

    A matrix has up to tens of thousands of tiles, so all-pairs attention is not
    affordable. Instead a small set of learned queries gathers a summary of every tile,
    and each tile then reads from that summary (the induced-set attention of Lee et al.,
    2019). The output projection starts at zero.
    """
    def __init__(self, latent: int, pos: torch.Tensor, dim: int, heads: int, inducing: int):
        super().__init__()
        self.register_buffer('pos', pos, persistent=False)
        self.inp = nn.Linear(latent + pos.shape[1] + 1, dim)
        self.inducing = nn.Parameter(torch.randn(inducing, dim) / math.sqrt(dim))
        self.gather = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.spread = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.out = nn.Linear(dim, latent)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def summarize(self, z: torch.Tensor, depth_key: float):
        """Embedded tiles [1, K, dim] and the matrix summary [1, inducing, dim]."""
        key = z.new_full((z.shape[0], 1), depth_key)
        h = self.inp(torch.cat((z, self.pos.to(z.dtype), key), dim=-1)).unsqueeze(0)
        q = self.inducing.to(h.dtype).unsqueeze(0)
        return h, self.norm(q + self.gather(q, h, h, need_weights=False)[0])

    def read(self, h: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Each tile reads from `context` (its own summary, or all matrices' summaries)."""
        return self.out(self.spread(h, context, context, need_weights=False)[0].squeeze(0))

    def forward(self, z: torch.Tensor, depth_key: float) -> torch.Tensor:
        h, summary = self.summarize(z, depth_key)
        return self.read(h, summary)


class FamilyExchange(nn.Module):
    """Lets the summaries of a layer's matrices attend to one another.

    Input: one summary per matrix family. Output: a single context holding all of
    them, each tagged with a learned family embedding. A few hundred tokens in total,
    so plain self-attention is cheap.
    """
    def __init__(self, families: int, dim: int, heads: int):
        super().__init__()
        self.family = nn.Parameter(torch.randn(families, 1, dim) / math.sqrt(dim))
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, summaries: list) -> torch.Tensor:
        s = torch.cat([x + self.family[i].to(x.dtype) for i, x in enumerate(summaries)], dim=1)
        return self.norm(s + self.attn(s, s, s, need_weights=False)[0])


class KVTransition(nn.Module):
    """Key-value memory used as the transition: same interface as the per-tile network.

    The query is the previous layer's code together with the depth key, so the content
    of one layer addresses the update that produces the next. Softmax addressing makes
    retrieval selective, and the number of slots sets how many distinct moves are held.
    The depth key in the query and the residual form keep the chain from settling on a
    fixed point (which would make every layer the same).
    """
    def __init__(self, in_dim: int, latent: int, slots: int, dim: int):
        super().__init__()
        self.query = nn.Linear(in_dim, dim)
        self.keys = nn.Parameter(torch.randn(slots, dim) / math.sqrt(dim))
        self.values = nn.Parameter(torch.randn(slots, latent) * 0.05)   # start near copying
        self.log_temp = nn.Parameter(torch.zeros(()))

    def address(self, h: torch.Tensor) -> torch.Tensor:
        scores = self.query(h) @ self.keys.to(h.dtype).T
        return torch.softmax(scores * self.log_temp.exp().to(h.dtype), dim=-1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.address(h) @ self.values.to(h.dtype)


class DepthMixer(nn.Module):
    """Attention over depth: a tile reads its own codes at every earlier layer.

    The recurrence sees only the previous layer. Here each tile queries the whole
    sequence of its earlier codes, so depth is modelled autoregressively and early
    layers stay directly reachable. Each layer's codes are projected to a key and a
    value once (`remember`) and carried forward, so a layer costs one small attention
    per tile over at most L-1 entries.
    """
    def __init__(self, latent: int, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.key = nn.Linear(latent + 1, dim)
        self.value = nn.Linear(latent + 1, dim)
        self.query = nn.Linear(latent + 1, dim)
        self.out = nn.Linear(dim, latent)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    @staticmethod
    def _keyed(z, idx, layers):
        return torch.cat((z, z.new_full((z.shape[0], 1), idx / max(1, layers - 1))), dim=-1)

    def remember(self, z: torch.Tensor, idx: int, layers: int):
        x = self._keyed(z, idx, layers)
        return self.key(x), self.value(x)

    def forward(self, last: torch.Tensor, memory, idx: int, layers: int) -> torch.Tensor:
        tiles, h = last.shape[0], self.heads
        q = self.query(self._keyed(last, idx, layers)).view(tiles, h, -1)
        keys = torch.stack([k for k, _ in memory]).to(q.dtype).view(len(memory), tiles, h, -1)
        vals = torch.stack([v for _, v in memory]).to(q.dtype).view(len(memory), tiles, h, -1)
        att = torch.softmax(torch.einsum('khd,lkhd->lkh', q, keys) / math.sqrt(q.shape[-1]), dim=0)
        return self.out(torch.einsum('lkh,lkhd->khd', att, vals).reshape(tiles, -1))


class _MixedTransition(nn.Module):
    """Holds the per-tile update and the attention modules under the name `transition`,
    so the original optimizer grouping gives them all the transition learning rate."""
    def __init__(self, mlp: nn.Module, mixer=None, depth=None):
        super().__init__()
        self.mlp = mlp
        if mixer is not None:
            self.mixer = mixer
        if depth is not None:
            self.depth = depth

    def forward(self, h):
        return self.mlp(h)


class IdentitySeed(nn.Module):
    """Seed codes as a function of unit identity instead of a stored table.

    Tiles are runs of `tile` consecutive entries in row-major order, so tile (i, j) holds
    the weights from input-channel run j into output unit i. Each output unit has a learned
    identity r_i and each input run a learned identity c_j; the seed code is
    g([r_i, c_j, r_i * c_j]). Indexing returns [tiles, latent], like the stored seed.
    The network is named `transition` so the trainer gives it the transition learning
    rate; the identities train at the seed learning rate.
    """
    def __init__(self, shape, tile: int, latent: int, dim: int, hidden: int):
        super().__init__()
        self.n_rows, self.n_cols = shape[0], shape[1] // tile
        self.rows = nn.Parameter(torch.randn(self.n_rows, dim))
        self.cols = nn.Parameter(torch.randn(self.n_cols, dim))
        self.transition = nn.Sequential(nn.Linear(3 * dim, hidden), nn.GELU(approximate='tanh'),
                                        nn.Linear(hidden, latent))
        self.register_buffer('gain', torch.ones(()))
        self.owns_rows = self.owns_cols = True
        self.calibrate()

    @torch.no_grad()
    def calibrate(self):
        """Fix the output scale so codes start with unit variance, like a stored seed."""
        self.gain.fill_(1.0)
        self.gain.copy_(1.0 / self[0].float().std().clamp_min(1e-6))

    def __getitem__(self, layer: int) -> torch.Tensor:
        r = self.rows[:, None, :].expand(-1, self.n_cols, -1)
        c = self.cols[None, :, :].expand(self.n_rows, -1, -1)
        z = self.transition(torch.cat((r, c, r * c), dim=-1)) * self.gain
        return z.reshape(self.n_rows * self.n_cols, -1)

    @property
    def device(self):
        return self.rows.device

    @property
    def dtype(self):
        return self.rows.dtype

    def numel(self) -> int:   # shared identity tables are counted once, by their owner
        own = sum(q.numel() for q in self.transition.parameters())
        return own + self.rows.numel() * self.owns_rows + self.cols.numel() * self.owns_cols


class _SharedU(nn.Module):
    """Stands in for the per-layer adapter factor U_l: one shared basis times a small
    per-layer core. Indexing by layer returns what the trainer expects, [out, r]."""
    def __init__(self, kind: str, layers: int, rows: int, rank: int):
        super().__init__()
        self.kind, self.layers = kind, layers
        self.basis = nn.Parameter(torch.randn(rows, rank) / math.sqrt(rank))
        if kind == 'diag':
            self.core = nn.Parameter(torch.ones(layers, rank))
        elif kind == 'full':
            self.core = nn.Parameter(torch.eye(rank).repeat(layers, 1, 1))
        else:  # gendiag: per-layer scales are a function of depth; nothing stored per layer
            self.net = nn.Sequential(nn.Linear(1, 64), nn.GELU(approximate='tanh'), nn.Linear(64, rank))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def __getitem__(self, layer: int) -> torch.Tensor:
        if self.kind == 'full':
            return self.basis @ self.core[layer]
        if self.kind == 'diag':
            return self.basis * self.core[layer]
        key = self.basis.new_full((1,), layer / max(1, self.layers - 1))
        return self.basis * (1 + self.net(key))

    def numel(self) -> int:  # what the trainer reports as per-layer adapter parameters
        return self.core.numel() if hasattr(self, 'core') else 0

    def shared_numel(self) -> int:
        return sum(p.numel() for p in self.parameters()) - self.numel()


class _SharedV(nn.Module):
    def __init__(self, cols: int, rank: int):
        super().__init__()
        self.basis = nn.Parameter(torch.zeros(cols, rank))

    def __getitem__(self, layer: int) -> torch.Tensor:
        return self.basis

    def numel(self) -> int:
        return 0

    def shared_numel(self) -> int:
        return self.basis.numel()


class ExtTensorGenerator(pg.TensorGenerator):
    def __init__(self, c, shape, scale, offset, **kw):
        super().__init__(c, shape, scale, offset, **kw)
        self.transition_mode = getattr(c, 'transition_mode', 'recurrent')
        self.generator_fp32 = bool(getattr(c, 'generator_fp32', False))
        if self.transition_mode == 'none' and hasattr(self, 'transition'):
            # z_l = z_{l-1} + 0 = z_0. Drops the transition parameters entirely, so
            # parameter counts and optimizer groups reflect what is actually stored.
            self.transition = _ZeroDelta(c.latent)
        if self.transition_mode == 'kv' and hasattr(self, 'transition'):
            self.transition = KVTransition(c.latent + 1, c.latent, c.kv_slots, c.tile_attn_dim)
        if (self.transition_mode in ATTN_MODES and hasattr(self, 'transition')
                and pg.is_matrix(shape) and self.blocks > 1):
            mixer = depth = None
            if self.transition_mode in TILE_MODES:
                mixer = TileMixer(c.latent, tile_positions(self.blocks, c.tile, shape),
                                  c.tile_attn_dim, c.tile_attn_heads, c.tile_attn_inducing)
            if self.transition_mode in DEPTH_MODES:
                depth = DepthMixer(c.latent, c.tile_attn_dim, c.tile_attn_heads)
            self.transition = _MixedTransition(self.transition, mixer, depth)
        if (getattr(c, 'seed_mode', 'table') == 'identity' and c.mode == 'latent'
                and pg.is_matrix(shape) and shape[1] % c.tile == 0):
            del self.seed
            self.seed = IdentitySeed(shape, c.tile, c.latent, c.identity_dim, c.identity_hidden)
        self.weight_norm = bool(getattr(c, 'weight_norm', False)) and pg.is_matrix(shape) \
            and hasattr(self, 'transition')
        if self.weight_norm:
            # Registered on the transition so the trainer gives it the transition learning rate.
            self.transition.register_parameter('weight_gain', nn.Parameter(torch.zeros(c.layers)))
        share = getattr(c, 'adapter_share', 'none')
        if share != 'none' and hasattr(self, 'low_rank_u'):
            rank = self.low_rank_u.shape[-1]
            del self.low_rank_u, self.low_rank_v
            self.low_rank_u = _SharedU(share, c.layers, shape[0], rank)
            self.low_rank_v = _SharedV(shape[1], rank)

    def _generate(self, layer, history):
        if (self.transition_mode == 'attn' and layer >= self.c.seeds
                and isinstance(getattr(self, 'transition', None), _MixedTransition)):
            last = history[-1]
            mixed = last + self.transition.mixer(last, layer / max(1, self.c.layers - 1))
            history = tuple(history[:-1]) + (mixed,)
        if self.transition_mode == 'inject' and layer >= self.c.seeds:
            # The transition reads (z_0, z_{l-1}); the residual base is still z_{l-1}.
            history = (self.seed[0].to(history[-1].dtype), history[-1])
        value, state = super().forward(layer, history)
        if self.weight_norm:
            rms = value.float().pow(2).mean().sqrt().clamp_min(1e-8)
            value = value * (self.scale * self.transition.weight_gain[layer].exp() / rms).to(value.dtype)
        if self.transition_mode == 'direct' and layer >= self.c.seeds:
            # Carry z_0 forward instead of z_l, so every layer is generated from the
            # seed and its depth key alone: z_l = z_0 + f(z_0, k_l).
            state = history[-1]
        return value, state

    def forward(self, layer, history):
        if not self.generator_fp32:
            return self._generate(layer, history)
        with torch.autocast(device_type=self.seed.device.type, enabled=False):
            return self._generate(layer, tuple(h.float() for h in history))


class ExtGPT(pg.GPT):
    """Adds the steps that need more than one generator call: attention across the
    matrices of a layer, and attention over the codes of earlier layers."""
    def __init__(self, c):
        super().__init__(c)
        mode = getattr(c, 'transition_mode', 'recurrent')
        self.cross_families = self.depth_families = ()
        self.share_pattern = getattr(c, 'share_pattern', 'none') if c.mode == 'dense' else 'none'
        if self.share_pattern != 'none':
            del self.blocks[c.share_unique:]      # keep only the stored layers
        if c.mode in ('dense', 'tied'):
            return
        seeds = {k: g.seed for k, g in self.generators.items() if isinstance(g.seed, IdentitySeed)}
        # One identity per residual-stream unit: shared by the matrices that write to the
        # stream, and one per input run shared by the matrices that read from it.
        for kind, owner, user in (('rows', 'attn_w', 'down_w'), ('cols', 'qkv_w', 'up_w')):
            if owner in seeds and user in seeds:
                setattr(seeds[user], kind, getattr(seeds[owner], kind))
                setattr(seeds[user], 'owns_' + kind, False)
                seeds[user].calibrate()
        wrapped = tuple(k for k, g in self.generators.items()
                        if isinstance(getattr(g, 'transition', None), _MixedTransition))
        if mode in DEPTH_MODES:
            self.depth_families = wrapped
        if mode in CROSS_MODES and len(wrapped) > 1:
            self.cross_families = wrapped
            # Stored under one family's `transition` so it trains at the transition
            # learning rate; it belongs to the layer, not to that family.
            self.generators[wrapped[0]].transition.exchange = FamilyExchange(
                len(wrapped), c.tile_attn_dim, c.tile_attn_heads)

    def counts(self):
        result = super().counts()
        if self.c.mode not in ('dense', 'tied'):
            result['shared_adapter_parameters'] = sum(
                m.shared_numel() for g in self.generators.values()
                for m in (getattr(g, 'low_rank_u', None), getattr(g, 'low_rank_v', None))
                if isinstance(m, (_SharedU, _SharedV)))
        return result

    def materialize(self):
        if self.share_pattern == 'none':
            return super().materialize()
        from dataclasses import replace
        dense = ExtGPT(replace(self.c, share_pattern='none', share_unique=0, checkpoint_blocks=False)).to(
            device=self.tokens.weight.device, dtype=self.tokens.weight.dtype)
        with torch.no_grad():
            for name in ('tokens', 'positions', 'final_norm'):
                getattr(dense, name).load_state_dict(getattr(self, name).state_dict())
            for i in range(self.c.layers):
                for k, v in self.layer(i, ())[0].items():
                    dense.blocks[i][k].copy_(v)
        return dense

    def _deltas(self, idx, last, past):
        key = idx / max(1, self.c.layers - 1)
        delta = {}
        if self.cross_families:
            mixers = [self.generators[k].transition.mixer for k in self.cross_families]
            pairs = [m.summarize(last[k], key) for m, k in zip(mixers, self.cross_families)]
            context = self.generators[self.cross_families[0]].transition.exchange([s for _, s in pairs])
            for k, m, (h, _) in zip(self.cross_families, mixers, pairs):
                delta[k] = m.read(h, context)
        for k in self.depth_families:
            d = self.generators[k].transition.depth(last[k], past[k], idx, self.c.layers)
            delta[k] = delta[k] + d if k in delta else d
        return delta

    def layer(self, idx, history, ablation='full'):
        if self.share_pattern != 'none':
            return self.blocks[shared_index(self.share_pattern, self.c.share_unique, self.c.layers, idx)], ()
        active = self.cross_families or self.depth_families
        past = history[-1].get(PAST) if history else None
        if active and idx >= self.c.seeds and history:
            last = history[-1]
            if getattr(self.c, 'generator_fp32', False):
                dev = next(v for k, v in last.items() if k != PAST).device.type
                with torch.autocast(device_type=dev, enabled=False):
                    delta = self._deltas(idx, {k: v.float() for k, v in last.items() if k != PAST},
                                         past and {k: tuple((a.float(), b.float()) for a, b in v)
                                                   for k, v in past.items()})
            else:
                delta = self._deltas(idx, last, past)
            history = tuple(history[:-1]) + ({**last, **{k: last[k] + d for k, d in delta.items()}},)
        p, new = super().layer(idx, history, ablation)
        if self.depth_families:
            # Carry every earlier layer's codes forward next to the usual one-step history.
            state = new[-1]
            state[PAST] = {
                k: (past[k] if past else ()) + (
                    self.generators[k].transition.depth.remember(state[k], idx, self.c.layers),)
                for k in self.depth_families}
        return p, new


class _ConfigFactory:
    """Callable replacement for `pg.Config` that builds `ExtConfig` with CLI defaults.

    Explicit keyword arguments win, so loading a checkpoint restores the stored
    transition_mode / generator_fp32 instead of the command-line defaults.
    """
    def __init__(self, **defaults):
        self.defaults = defaults

    def __call__(self, **kw):
        return ExtConfig(**{**self.defaults, **kw})


@contextmanager
def installed(transition_mode: str = 'recurrent', generator_fp32: bool = False, **tile_attn):
    # **tile_attn also carries adapter_share; every key is an ExtConfig field.
    """Temporarily route predict_gpt2's Config / TensorGenerator through the extension."""
    saved = pg.Config, pg.TensorGenerator, pg.GPT
    pg.Config = _ConfigFactory(transition_mode=transition_mode, generator_fp32=generator_fp32, **tile_attn)
    pg.TensorGenerator = ExtTensorGenerator
    pg.GPT = ExtGPT
    try:
        yield
    finally:
        pg.Config, pg.TensorGenerator, pg.GPT = saved


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(prog='python -m weightlab.dawg_ext', add_help=False, allow_abbrev=False)  # --tile must pass through
    p.add_argument('--transition-mode', choices=TRANSITION_MODES, default='recurrent',
                   help='depth evolution mode (recurrent, direct, none, ...)')
    p.add_argument('--generator-fp32', action='store_true',
                   help='run weight generation in FP32 inside AMP training')
    p.add_argument('--tile-attn-dim', type=int, default=64)
    p.add_argument('--tile-attn-heads', type=int, default=4)
    p.add_argument('--tile-attn-inducing', type=int, default=64)
    p.add_argument('--adapter-share', choices=ADAPTER_SHARES, default='none')
    p.add_argument('--kv-slots', type=int, default=256)
    p.add_argument('--weight-norm', action='store_true')
    p.add_argument('--seed-mode', choices=('table', 'identity'), default='table')
    p.add_argument('--identity-dim', type=int, default=64)
    p.add_argument('--identity-hidden', type=int, default=512)
    p.add_argument('--share-pattern', choices=SHARE_PATTERNS, default='none')
    p.add_argument('--share-unique', type=int, default=0)
    if '-h' in argv or '--help' in argv:
        p.print_help()
        print()
    ext, rest = p.parse_known_args(argv)
    saved_argv = sys.argv
    sys.argv = [saved_argv[0]] + rest
    try:
        with installed(ext.transition_mode, ext.generator_fp32, tile_attn_dim=ext.tile_attn_dim,
                       tile_attn_heads=ext.tile_attn_heads, tile_attn_inducing=ext.tile_attn_inducing,
                       adapter_share=ext.adapter_share, kv_slots=ext.kv_slots,
                       share_pattern=ext.share_pattern, share_unique=ext.share_unique,
                       seed_mode=ext.seed_mode, identity_dim=ext.identity_dim, weight_norm=ext.weight_norm,
                       identity_hidden=ext.identity_hidden):
            pg.main()
    finally:
        sys.argv = saved_argv


if __name__ == '__main__':
    main()
