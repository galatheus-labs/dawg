"""Train a GPT-2-style language model whose block parameters are generated across depth.

No pretrained teacher or weight reconstruction loss is required. The entire recurrence
is differentiable and optimized by next-token cross entropy.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .device import (configure_fp32_precision, device_info, manual_seed_all,
                     max_memory_allocated, reset_peak_memory_stats,
                     resolve_amp_mode, resolve_device, synchronize)


def is_matrix(shape):
    return len(shape) == 2


@dataclass(frozen=True)
class Config:
    vocab: int = 50257
    context: int = 128
    width: int = 128
    heads: int = 4
    layers: int = 8
    mode: str = 'latent'  # dense, tied, independent, weight, latent
    history: int = 2
    seeds: int = 1
    tile: int = 64
    latent: int = 8
    predictor_hidden: int = 32
    correction: int = 0
    depth_key: bool = False
    nonlinear_decoder: bool = False
    checkpoint_blocks: bool = False
    transition_norm: bool = False
    conv_kernel: int = 0
    low_rank: int = 0
    attn_low_rank: int = -1
    qkv_low_rank: int = -1
    mlp_low_rank: int = -1
    transition_layers: int = 2
    decoder_banks: int = 1
    lora_alpha: float = 0.0
    decoder_residual: str = 'none'  # none, all, attn, mlp, qkv, out_attn

    def rank_for(self, name: str, shape: tuple[int, ...]) -> int:
        """Resolve effective per-layer low-rank adapter rank for a parameter family.

        Defaults (-1) inherit `low_rank`. Setting `attn_low_rank` covers both attention
        matrices (`qkv_w` and `attn_w`) unless `qkv_low_rank` explicitly overrides `qkv_w`.
        """
        if not is_matrix(shape):
            return 0
        if name == 'qkv_w':
            if self.qkv_low_rank >= 0:
                return self.qkv_low_rank
            if self.attn_low_rank >= 0:
                return self.attn_low_rank
            return self.low_rank
        if name == 'attn_w':
            return self.attn_low_rank if self.attn_low_rank >= 0 else self.low_rank
        if name in ('up_w', 'down_w'):
            return self.mlp_low_rank if self.mlp_low_rank >= 0 else self.low_rank
        return self.low_rank

    def lora_scale_for(self, rank: int) -> float:
        """Resolve LoRA rank multiplier (lora_alpha / rank when lora_alpha > 0, else 1.0)."""
        if rank <= 0 or self.lora_alpha <= 0:
            return 1.0
        return float(self.lora_alpha) / float(rank)

    def has_any_low_rank(self) -> bool:
        return any(r > 0 for r in (self.low_rank, self.attn_low_rank, self.qkv_low_rank, self.mlp_low_rank))

    def has_decoder_residual(self, name: str, shape: tuple[int, ...]) -> bool:
        """Return True if 2D matrix family `name` receives per-layer decoder residuals."""
        if not is_matrix(shape) or self.decoder_residual == 'none':
            return False
        if self.decoder_residual == 'all':
            return name in ('qkv_w', 'attn_w', 'up_w', 'down_w')
        if self.decoder_residual == 'attn':
            return name in ('qkv_w', 'attn_w')
        if self.decoder_residual == 'mlp':
            return name in ('up_w', 'down_w')
        if self.decoder_residual == 'qkv':
            return name == 'qkv_w'
        if self.decoder_residual == 'out_attn':
            return name == 'attn_w'
        return False

    def validate(self):
        if self.mode not in ('dense', 'tied', 'independent', 'weight', 'latent'):
            raise ValueError('unknown mode')
        if min(self.vocab, self.context, self.width, self.heads, self.layers,
               self.tile, self.latent, self.predictor_hidden) < 1 or self.width % self.heads:
            raise ValueError('invalid model dimensions')
        if self.context < 2 or self.vocab < 2 or self.correction < 0 or self.low_rank < 0:
            raise ValueError('invalid context/vocab/correction/low_rank')
        if any(r < -1 for r in (self.attn_low_rank, self.qkv_low_rank, self.mlp_low_rank)):
            raise ValueError('family low_rank overrides must be >= -1')
        if self.decoder_banks < 1:
            raise ValueError('decoder_banks must be >= 1')
        if self.lora_alpha < 0:
            raise ValueError('lora_alpha must be >= 0')
        if self.decoder_residual not in ('none', 'all', 'attn', 'mlp', 'qkv', 'out_attn'):
            raise ValueError('decoder_residual must be one of: none, all, attn, mlp, qkv, out_attn')
        if self.decoder_residual != 'none' and self.mode in ('dense', 'tied'):
            raise ValueError('decoder_residual is only used by generator modes')
        if self.conv_kernel != 0 and (self.conv_kernel < 3 or self.conv_kernel % 2 == 0):
            raise ValueError('conv_kernel must be 0 or an odd integer >= 3')
        if self.transition_layers < 2:
            raise ValueError('transition_layers must be >= 2')
        if self.mode in ('weight', 'latent'):
            if not (1 <= self.history < self.layers and 1 <= self.seeds < self.layers):
                raise ValueError('history and seeds must be between 1 and layers-1')
        elif self.correction:
            raise ValueError('corrections are only used by predictive modes')
        return self


def specs(c):
    """name -> (shape, initialization / decoding scale, additive offset)."""
    d = c.width
    residual = .02 / math.sqrt(2 * c.layers)
    return {
        'ln1_w': ((d,), .02, 1.), 'ln1_b': ((d,), .02, 0.),
        'qkv_w': ((3*d, d), .02, 0.), 'qkv_b': ((3*d,), .02, 0.),
        'attn_w': ((d, d), residual, 0.), 'attn_b': ((d,), .02, 0.),
        'ln2_w': ((d,), .02, 1.), 'ln2_b': ((d,), .02, 0.),
        'up_w': ((4*d, d), .02, 0.), 'up_b': ((4*d,), .02, 0.),
        'down_w': ((d, 4*d), residual, 0.), 'down_b': ((d,), .02, 0.),
    }


def compute_bank_indices(blocks: int, tile: int, shape: tuple[int, ...], n_banks: int,
                         use_2d_patch: bool = False, grid_w: int = 0) -> torch.Tensor:
    """Assign each tile k in [0, blocks) to a decoder bank b in [0, n_banks).

    For 2D matrices whose row width divides evenly into tiles, uses a 2D cyclic
    Latin-square index `(row_idx + col_idx) % n_banks` so both every output-neuron
    row AND every 64-column vertical strip cycle across all `n_banks` subspaces.
    """
    k = torch.arange(blocks, dtype=torch.long)
    if n_banks <= 1:
        return torch.zeros_like(k)
    if use_2d_patch and grid_w > 0:
        return ((k // grid_w) + (k % grid_w)) % n_banks
    if is_matrix(shape) and shape[1] % tile == 0:
        cols = shape[1] // tile
        return ((k // cols) + (k % cols)) % n_banks
    return k % n_banks


class TensorGenerator(nn.Module):
    """One shared transition/decoder for a parameter family, applied to aligned tiles.

    Weight mode uses the actual previous *normalized decoded* weight tiles. Latent
    mode uses their generator states. No original teacher weights are supplied.
    """
    def __init__(self, c, shape, scale, offset, *, rank=None, use_decoder_residual=False):
        super().__init__()
        rank = c.low_rank if rank is None else rank
        self.c, self.shape, self.scale, self.offset = c, shape, scale, offset
        self.low_rank = rank
        self.lora_scale = c.lora_scale_for(rank)
        self.count = math.prod(shape)
        self.blocks = (self.count + c.tile - 1) // c.tile
        ps = math.isqrt(c.tile)
        self.use_2d_patch = bool(
            c.conv_kernel > 0 and is_matrix(shape) and ps * ps == c.tile
            and shape[0] % ps == 0 and shape[1] % ps == 0
        )
        self.patch_side = ps if self.use_2d_patch else 0
        self.grid_h = shape[0] // ps if self.use_2d_patch else 0
        self.grid_w = shape[1] // ps if self.use_2d_patch else 0
        n = c.layers if c.mode == 'independent' else c.seeds
        self.seed = nn.Parameter(torch.empty(n, self.blocks, c.latent))
        with torch.no_grad():
            if is_matrix(shape):
                self.seed.normal_()
            else:
                self.seed.zero_()
        self.eff_decoder_banks = (
            min(c.decoder_banks, self.blocks)
            if (c.decoder_banks > 1 and is_matrix(shape))
            else 1
        )
        if self.eff_decoder_banks == 1:
            self.decoder = nn.Linear(c.latent, c.tile, bias=False)
            nn.init.normal_(self.decoder.weight, std=1 / math.sqrt(c.latent))
            self.balanced_banks = False
        else:
            m = self.eff_decoder_banks
            self.decoder_banks = nn.Parameter(torch.empty(m, c.tile, c.latent))
            nn.init.normal_(self.decoder_banks, std=1 / math.sqrt(c.latent))
            b_idx = compute_bank_indices(
                self.blocks, c.tile, shape, m,
                use_2d_patch=self.use_2d_patch, grid_w=self.grid_w,
            )
            perm = torch.argsort(b_idx, stable=True)
            inv_perm = torch.argsort(perm)
            counts = torch.bincount(b_idx, minlength=m)
            self.balanced_banks = bool((self.blocks % m == 0) and (counts == (self.blocks // m)).all())
            self.register_buffer('bank_idx', b_idx, persistent=False)
            self.register_buffer('bank_perm', perm, persistent=False)
            self.register_buffer('bank_inv_perm', inv_perm, persistent=False)
        if use_decoder_residual and is_matrix(shape):
            if self.eff_decoder_banks == 1:
                self.decoder_residual = nn.Parameter(torch.zeros(c.layers, c.tile, c.latent))
            else:
                self.decoder_residual = nn.Parameter(
                    torch.zeros(c.layers, self.eff_decoder_banks, c.tile, c.latent)
                )
        if c.nonlinear_decoder:
            self.extra = nn.Linear(c.latent, c.tile, bias=False)
            nn.init.normal_(self.extra.weight, std=1 / math.sqrt(c.latent))
        if rank > 0 and is_matrix(shape):
            self.low_rank_u = nn.Parameter(torch.empty(c.layers, shape[0], rank))
            self.low_rank_v = nn.Parameter(torch.zeros(c.layers, shape[1], rank))
            nn.init.normal_(self.low_rank_u, std=1 / math.sqrt(rank))
        if c.mode != 'independent':
            state_width = c.tile if c.mode == 'weight' else c.latent
            base_in = c.history * state_width
            if c.conv_kernel:
                if self.use_2d_patch:
                    self.spatial_conv = nn.Conv2d(
                        state_width, state_width, kernel_size=c.conv_kernel,
                        padding=c.conv_kernel // 2, groups=state_width)
                else:
                    self.spatial_conv = nn.Conv1d(
                        state_width, state_width, kernel_size=c.conv_kernel,
                        padding=c.conv_kernel // 2, groups=state_width)
                nn.init.normal_(self.spatial_conv.weight, std=.05 / c.conv_kernel)
                nn.init.zeros_(self.spatial_conv.bias)
            if c.transition_norm:
                self.trans_norm = nn.RMSNorm(base_in)
                self.layer_emb = nn.Embedding(c.layers, c.latent)
                nn.init.normal_(self.layer_emb.weight, std=.02)
                self.ada_proj = nn.Linear(c.latent, 2 * base_in + c.latent)
                nn.init.zeros_(self.ada_proj.weight)
                nn.init.zeros_(self.ada_proj.bias)
                with torch.no_grad():
                    self.ada_proj.bias[2 * base_in:].fill_(0.2)
            layers = [nn.Linear(base_in + int(c.depth_key), c.predictor_hidden), nn.GELU(approximate='tanh')]
            for _ in range(c.transition_layers - 2):
                layers.extend([nn.Linear(c.predictor_hidden, c.predictor_hidden), nn.GELU(approximate='tanh')])
            layers.append(nn.Linear(c.predictor_hidden, c.latent))
            self.transition = nn.Sequential(*layers)
            # Start near copying the last state, but with a nonzero trainable transition.
            nn.init.normal_(self.transition[-1].weight, std=.05 / math.sqrt(c.predictor_hidden))
            nn.init.zeros_(self.transition[-1].bias)
            if c.mode == 'weight':
                if self.eff_decoder_banks == 1:
                    self.feedback = nn.Linear(c.tile, c.latent, bias=False)
                    with torch.no_grad():
                        self.feedback.weight.copy_(torch.linalg.pinv(self.decoder.weight))
                else:
                    self.feedback_banks = nn.Parameter(
                        torch.empty(self.eff_decoder_banks, c.latent, c.tile)
                    )
                    with torch.no_grad():
                        for b_id in range(self.eff_decoder_banks):
                            self.feedback_banks[b_id].copy_(torch.linalg.pinv(self.decoder_banks[b_id]))
            if c.correction:
                self.innovations = nn.Parameter(torch.zeros(c.layers-c.seeds, self.blocks, c.correction))
                self.innovation_map = nn.Linear(c.correction, c.latent, bias=False)
                nn.init.normal_(self.innovation_map.weight, std=1 / math.sqrt(c.correction))

    def _apply_banks(self, x: torch.Tensor, bank_weights: torch.Tensor) -> torch.Tensor:
        """Apply position-indexed linear banks `[M, out_dim, in_dim]` to `[blocks, in_dim]`."""
        m, out_dim, in_dim = bank_weights.shape
        if self.balanced_banks:
            grouped = x.index_select(0, self.bank_perm).reshape(m, self.blocks // m, in_dim)
            out = torch.bmm(grouped, bank_weights.transpose(1, 2))
            return out.reshape(self.blocks, out_dim).index_select(0, self.bank_inv_perm)
        out = x.new_empty(self.blocks, out_dim)
        for b_id in range(m):
            idx = (self.bank_idx == b_id).nonzero(as_tuple=True)[0]
            if idx.numel():
                out.index_copy_(0, idx, F.linear(x.index_select(0, idx), bank_weights[b_id]))
        return out

    def _apply_spatial_conv(self, state):
        if self.use_2d_patch:
            x = state.transpose(0, 1).reshape(1, state.shape[1], self.grid_h, self.grid_w)
            y = self.spatial_conv(x).reshape(state.shape[1], self.blocks).transpose(0, 1)
        else:
            x = state.transpose(0, 1).unsqueeze(0)
            y = self.spatial_conv(x).squeeze(0).transpose(0, 1)
        return state + y

    def decoder_input(self, z):
        """Transform codes for readout without changing the recurrent latent state."""
        return z

    def forward(self, layer, history):
        c = self.c
        if c.mode == 'independent' or layer < c.seeds:
            z = self.seed[layer]
        else:
            # Zero padding gives a fixed-size N-history model even with a single seed.
            recent = history[-c.history:]
            if not recent:
                raise ValueError('missing prior generated state')
            last_raw = recent[-1]
            if c.conv_kernel:
                recent = tuple(recent[:-1]) + (self._apply_spatial_conv(last_raw),)
            inputs = [torch.zeros_like(recent[-1])] * (c.history-len(recent)) + list(recent)
            h_in = torch.cat(inputs, dim=-1)
            gate = None
            if c.transition_norm:
                base_in = h_in.shape[-1]
                shift, scale, gate = self.ada_proj(self.layer_emb.weight[layer]).split(
                    [base_in, base_in, c.latent], dim=-1)
                h_in = self.trans_norm(h_in) * (1 + scale) + shift
            if c.depth_key:
                h_in = torch.cat((h_in, last_raw.new_full((self.blocks, 1), layer/max(1, c.layers-1))), dim=-1)
            if c.mode == 'weight':
                last = (
                    self.feedback(last_raw)
                    if self.eff_decoder_banks == 1
                    else self._apply_banks(last_raw, self.feedback_banks)
                )
            else:
                last = last_raw
            delta = self.transition(h_in)
            if gate is not None:
                delta = delta * gate
            z = last + delta
            if c.correction:
                z = z + self.innovation_map(self.innovations[layer-c.seeds])
        latent_state = z
        z = self.decoder_input(z)
        if self.eff_decoder_banks == 1:
            dec_w = (self.decoder.weight + self.decoder_residual[layer]
                     if hasattr(self, 'decoder_residual') else self.decoder.weight)
            w = F.linear(z, dec_w)
        else:
            dec_b = (self.decoder_banks + self.decoder_residual[layer]
                     if hasattr(self, 'decoder_residual') else self.decoder_banks)
            w = self._apply_banks(z, dec_b)
        if c.nonlinear_decoder:
            w = w + .1 * torch.tanh(self.extra(z))
        # Padding is not part of the layer: mask it before feedback to prevent an
        # invisible side channel. Returned weights use the ordinary F.linear layout.
        if self.count % c.tile:
            flat = w.reshape(-1)[:self.count]
            w = F.pad(flat, (0, self.blocks*c.tile-self.count)).reshape(self.blocks, c.tile)
        if self.use_2d_patch:
            ps = self.patch_side
            value = w.reshape(self.grid_h, self.grid_w, ps, ps).permute(0, 2, 1, 3).reshape(self.shape)
        else:
            value = w.reshape(-1)[:self.count].reshape(self.shape)
        if hasattr(self, 'low_rank_u'):
            lr_delta = self.low_rank_u[layer] @ self.low_rank_v[layer].T
            if self.lora_scale != 1.0:
                lr_delta = lr_delta * self.lora_scale
            value = value + lr_delta
        # Keep small bias/norm deltas in parameter precision, particularly near 1.
        if not is_matrix(self.shape):
            value = value.to(self.seed.dtype)
        value = value * self.scale + self.offset
        state = w if c.mode == 'weight' else latent_state
        return value, state


def block(x, p, heads):
    b, t, d = x.shape
    n = F.layer_norm(x, (d,), p['ln1_w'].to(x.dtype), p['ln1_b'].to(x.dtype), 1e-5)
    q, k, v = F.linear(n, p['qkv_w'], p['qkv_b']).split(d, dim=-1)
    q, k, v = (a.reshape(b, t, heads, d//heads).transpose(1, 2) for a in (q,k,v))
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    a = a.transpose(1, 2).contiguous().reshape(b,t,d)
    x = x + F.linear(a, p['attn_w'], p['attn_b'])
    n = F.layer_norm(x, (d,), p['ln2_w'].to(x.dtype), p['ln2_b'].to(x.dtype), 1e-5)
    n = F.gelu(F.linear(n, p['up_w'], p['up_b']), approximate='tanh')
    return x + F.linear(n, p['down_w'], p['down_b'])


class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c.validate()
        self.spec = specs(c)
        self.tokens = nn.Embedding(c.vocab, c.width)
        self.positions = nn.Embedding(c.context, c.width)
        self.final_norm = nn.LayerNorm(c.width, eps=1e-5)
        nn.init.normal_(self.tokens.weight, std=.02)
        nn.init.normal_(self.positions.weight, std=.02)
        if c.mode in ('dense', 'tied'):
            self.blocks = nn.ModuleList()
            for _ in range(c.layers if c.mode == 'dense' else 1):
                p = nn.ParameterDict()
                for name, (shape, scale, offset) in self.spec.items():
                    a = torch.empty(shape)
                    if is_matrix(shape):
                        a.normal_(std=scale)
                    else:
                        a.fill_(offset)
                    p[name] = nn.Parameter(a)
                self.blocks.append(p)
            if c.mode == 'tied' and c.has_any_low_rank():
                # Relaxed-recursive-style baseline: shared block + stored per-layer low-rank delta,
                # W_l = W_tied + scale * lora_scale * U_l V_l^T.
                tlr = nn.ParameterDict()
                for name, (shape, scale, offset) in self.spec.items():
                    r = c.rank_for(name, shape)
                    if r > 0 and is_matrix(shape):
                        u = torch.empty(c.layers, shape[0], r).normal_(std=1 / math.sqrt(r))
                        tlr[name + '_u'] = nn.Parameter(u)
                        tlr[name + '_v'] = nn.Parameter(torch.zeros(c.layers, shape[1], r))
                if len(tlr):
                    self.tied_low_rank = tlr
        else:
            self.generators = nn.ModuleDict({
                k: TensorGenerator(
                    c, *s,
                    rank=c.rank_for(k, s[0]),
                    use_decoder_residual=c.has_decoder_residual(k, s[0]),
                )
                for k, s in self.spec.items()
            })

    def layer(self, idx, history, ablation="full"):
        if self.c.mode in ('dense', 'tied'):
            p = self.blocks[idx if self.c.mode == 'dense' else 0]
            if hasattr(self, 'tied_low_rank'):
                lr = self.tied_low_rank
                p = {
                    k: (
                        v + (self.spec[k][1] * self.c.lora_scale_for(lr[k + '_u'].shape[-1]))
                        * (lr[k + '_u'][idx] @ lr[k + '_v'][idx].T)
                        if k + '_u' in lr else v
                    )
                    for k, v in p.items()
                }
            return p, ()
        p, state = {}, {}
        for name, gen in self.generators.items():
            prior = tuple(h[name] for h in history)
            if ablation == 'last-only' and len(prior) > 1:
                prior = tuple(torch.zeros_like(h) for h in prior[:-1]) + prior[-1:]
            elif ablation == 'zero':
                prior = tuple(torch.zeros_like(h) for h in prior)
            elif ablation == 'reverse-older' and len(prior) > 2:
                prior = prior[:-1][::-1] + prior[-1:]
            p[name], state[name] = gen(idx, prior)
        if self.c.mode == 'independent':
            return p, ()
        return p, (history + (state,))[-self.c.history:]

    def step(self, x, history, *, idx, ablation="full"):
        p, history = self.layer(idx, history, ablation)
        return block(x, p, self.c.heads), history

    def forward(self, ids, ablation="full"):
        if ablation not in ("full","last-only","zero","reverse-older"):
            raise ValueError("unknown history ablation")
        if ids.ndim != 2 or ids.shape[1] > self.c.context:
            raise ValueError('expected [batch, time] within context limit')
        x = self.tokens(ids) + self.positions(torch.arange(ids.shape[1], device=ids.device))
        history = ()
        for i in range(self.c.layers):
            step = partial(self.step, idx=i, ablation=ablation)
            if self.c.checkpoint_blocks and self.training and torch.is_grad_enabled():
                x, history = checkpoint(step, x, history, use_reentrant=False)
            else:
                x, history = step(x, history)
        return F.linear(self.final_norm(x), self.tokens.weight)

    def counts(self):
        block_dense = sum(math.prod(s[0]) for s in self.spec.values()) * self.c.layers
        shared = sum(p.numel() for m in (self.tokens,self.positions,self.final_norm) for p in m.parameters())
        stored = sum(p.numel() for p in self.parameters())
        result = dict(stored=stored, dense_equivalent=block_dense+shared,
                      stored_blocks=stored-shared, dense_blocks=block_dense, shared=shared,
                      block_parameter_ratio=block_dense/(stored-shared),
                      total_parameter_ratio=(block_dense+shared)/stored,
                      raw_parameter_bytes=sum(p.numel()*p.element_size() for p in self.parameters()))
        if self.c.mode not in ('dense','tied'):
            result['seed_parameters'] = sum(g.seed.numel() for g in self.generators.values())
            result['correction_parameters'] = sum(g.innovations.numel() for g in self.generators.values() if hasattr(g,'innovations'))
            result['low_rank_parameters'] = sum(g.low_rank_u.numel()+g.low_rank_v.numel() for g in self.generators.values() if hasattr(g,'low_rank_u'))
            result['low_rank_by_family'] = {
                k: g.low_rank_u.numel() + g.low_rank_v.numel()
                for k, g in self.generators.items() if hasattr(g, 'low_rank_u')
            }
            result['decoder_residual_parameters'] = sum(
                g.decoder_residual.numel() for g in self.generators.values() if hasattr(g, 'decoder_residual')
            )
            result['decoder_residual_by_family'] = {
                k: g.decoder_residual.numel()
                for k, g in self.generators.items() if hasattr(g, 'decoder_residual')
            }
            result['decoder_parameters'] = sum(
                (g.decoder_banks.numel() if hasattr(g, 'decoder_banks') else g.decoder.weight.numel())
                + (g.decoder_residual.numel() if hasattr(g, 'decoder_residual') else 0)
                + (g.extra.weight.numel() if hasattr(g, 'extra') else 0)
                for g in self.generators.values()
            )
            result['generator_parameters'] = result['stored_blocks']-result['seed_parameters']-result['correction_parameters']-result['low_rank_parameters']
        elif hasattr(self, 'tied_low_rank'):
            result['low_rank_parameters'] = sum(p.numel() for p in self.tied_low_rank.parameters())
            result['low_rank_by_family'] = {
                k[:-2]: self.tied_low_rank[k].numel() + self.tied_low_rank[k[:-2] + '_v'].numel()
                for k in self.tied_low_rank if k.endswith('_u')
            }
        return result

    @torch.no_grad()
    def materialize(self):
        dense = GPT(replace(self.c, mode='dense', correction=0, low_rank=0,
                            attn_low_rank=-1, qkv_low_rank=-1, mlp_low_rank=-1,
                            conv_kernel=0, transition_norm=False, transition_layers=2,
                            decoder_banks=1, lora_alpha=0.0, decoder_residual='none',
                            checkpoint_blocks=False)).to(
            device=self.tokens.weight.device, dtype=self.tokens.weight.dtype)
        for name in ('tokens', 'positions', 'final_norm'):
            getattr(dense,name).load_state_dict(getattr(self,name).state_dict())
        history = ()
        for i in range(self.c.layers):
            p, history = self.layer(i, history)
            for k,v in p.items():
                dense.blocks[i][k].copy_(v)
        return dense

    @torch.no_grad()
    def depth_stats(self):
        """Descriptive weight drift, not an accuracy or compression claim."""
        out, prev, history = [], None, ()
        for i in range(self.c.layers):
            p, history = self.layer(i, history)
            row = {'layer': i, 'seed': i < self.c.seeds if self.c.mode in ('latent','weight') else None}
            if prev is not None:
                for k in ('qkv_w','attn_w','up_w','down_w'):
                    a, b = p[k].float().flatten(), prev[k].float().flatten()
                    row[k+'_cos'] = float(F.cosine_similarity(a,b,dim=0))
                    row[k+'_rel_change'] = float((a-b).norm()/b.norm().clamp_min(1e-12))
            out.append(row)
            prev = p
        return out


def build_optimizer_groups(model: GPT, args) -> tuple[list[dict], list[dict]]:
    """Construct decoupled AdamW parameter groups with optional LR-matched weight decay.

    Because generated weights `z @ D^T` and low-rank adapters `U @ V^T` are bilinear
    products of two decayed factor tensors, decoupled AdamW weight decay under a shared
    `weight_decay = lambda` shrinks their product at rate `2 * lr_group * lambda` per step
    (66.7x faster than `lr_base * lambda` when `lr_group = 0.01` vs `lr_base = 3e-4`).
    Passing `--scale-matched-wd` sets `wd_bilinear = base_wd * base_lr / (2 * lr_group)`
    and `wd_transition = base_wd * base_lr / lr_trans` so every parameter group matches
    the effective L2 decay rate of a standard dense transformer.
    """
    c = model.c
    base_lr = float(args.lr)
    base_wd = float(args.weight_decay)
    gen_lr = float(getattr(args, 'generator_lr', 0.0) or 0.0)
    trans_lr = float(getattr(args, 'transition_lr', 0.0) or 0.0)
    lowrank_lr = float(getattr(args, 'low_rank_lr', 0.0) or 0.0)
    gen_wd_arg = float(getattr(args, 'generator_weight_decay', -1.0))
    trans_wd_arg = float(getattr(args, 'transition_weight_decay', -1.0))
    lowrank_wd_arg = float(getattr(args, 'low_rank_weight_decay', -1.0))
    scale_matched_wd = bool(getattr(args, 'scale_matched_wd', False))

    if gen_lr < 0 or trans_lr < 0 or lowrank_lr < 0:
        raise ValueError('generator_lr, transition_lr and low_rank_lr must be non-negative')
    if gen_wd_arg < -1 or trans_wd_arg < -1 or lowrank_wd_arg < -1:
        raise ValueError('weight_decay overrides must be >= 0 (or -1 to inherit)')

    has_custom_split = (
        gen_lr > 0 or trans_lr > 0 or lowrank_lr > 0 or scale_matched_wd
        or gen_wd_arg >= 0 or trans_wd_arg >= 0 or lowrank_wd_arg >= 0
    )

    def resolve_bilinear_wd(group_lr: float, explicit_wd: float) -> float:
        if explicit_wd >= 0:
            return explicit_wd
        if scale_matched_wd and group_lr > 0:
            return base_wd * (base_lr / (2.0 * group_lr))
        return base_wd

    def resolve_linear_wd(group_lr: float, explicit_wd: float) -> float:
        if explicit_wd >= 0:
            return explicit_wd
        if scale_matched_wd and group_lr > 0:
            return base_wd * (base_lr / group_lr)
        return base_wd

    param_groups: list[dict] = []
    if has_custom_split and c.mode not in ('dense', 'tied'):
        seed_dec_params, trans_params, lowrank_params, other_params = [], [], [], []
        for n, p in model.named_parameters():
            if not n.startswith('generators.'):
                other_params.append(p)
            elif any(tok in n for tok in ('.transition.', '.feedback.', '.feedback_banks',
                                          '.spatial_conv.', '.layer_emb.', '.ada_proj.', '.trans_norm.')):
                trans_params.append(p)
            elif '.low_rank_u' in n or '.low_rank_v' in n:
                lowrank_params.append(p)
            else:
                seed_dec_params.append(p)
        param_groups.append({'group_name': 'base', 'params': other_params,
                             'lr': base_lr, 'base_lr': base_lr, 'weight_decay': base_wd})
        lr_sd = gen_lr if gen_lr > 0 else base_lr
        wd_sd = resolve_bilinear_wd(lr_sd, gen_wd_arg)
        if seed_dec_params:
            param_groups.append({'group_name': 'seed_decoder', 'params': seed_dec_params,
                                 'lr': lr_sd, 'base_lr': lr_sd, 'weight_decay': wd_sd})
        if trans_params:
            lr_tr = trans_lr if trans_lr > 0 else base_lr
            wd_tr = resolve_linear_wd(lr_tr, trans_wd_arg)
            param_groups.append({'group_name': 'transition', 'params': trans_params,
                                 'lr': lr_tr, 'base_lr': lr_tr, 'weight_decay': wd_tr})
        if lowrank_params:
            lr_lr = lowrank_lr if lowrank_lr > 0 else lr_sd
            eff_lr_wd_arg = lowrank_wd_arg if lowrank_wd_arg >= 0 else gen_wd_arg
            wd_lr = resolve_bilinear_wd(lr_lr, eff_lr_wd_arg)
            param_groups.append({'group_name': 'low_rank', 'params': lowrank_params,
                                 'lr': lr_lr, 'base_lr': lr_lr, 'weight_decay': wd_lr})
    elif c.mode == 'tied' and hasattr(model, 'tied_low_rank'):
        lr_lr = lowrank_lr if lowrank_lr > 0 else (gen_lr if gen_lr > 0 else base_lr)
        eff_lr_wd_arg = lowrank_wd_arg if lowrank_wd_arg >= 0 else gen_wd_arg
        wd_lr = resolve_bilinear_wd(lr_lr, eff_lr_wd_arg)
        lowrank_params = list(model.tied_low_rank.parameters())
        ids = {id(p) for p in lowrank_params}
        param_groups = [
            {'group_name': 'base', 'params': [p for p in model.parameters() if id(p) not in ids],
             'lr': base_lr, 'base_lr': base_lr, 'weight_decay': base_wd},
            {'group_name': 'low_rank', 'params': lowrank_params,
             'lr': lr_lr, 'base_lr': lr_lr, 'weight_decay': wd_lr},
        ]
    else:
        param_groups = [{'group_name': 'base', 'params': list(model.parameters()),
                         'lr': base_lr, 'base_lr': base_lr, 'weight_decay': base_wd}]

    meta = [
        {
            'name': g['group_name'],
            'lr': g['base_lr'],
            'weight_decay': g['weight_decay'],
            'num_tensors': len(g['params']),
            'num_params': sum(p.numel() for p in g['params']),
        }
        for g in param_groups
    ]
    return param_groups, meta


def synthetic(vocab, count, seed):
    # Repeat a simple predictable cycle with random restart positions. Not text.
    rng = np.random.default_rng(seed)
    base = rng.integers(0, vocab, size=31, dtype=np.int64)
    return np.resize(np.roll(base, seed % len(base)), count)


def load_data(args, c):
    if args.synthetic:
        # Same generating pattern, separate offsets (smoke test only).
        data = synthetic(c.vocab, max(8192, 4*c.context), args.seed)
        return data[:len(data)//2], data[len(data)//2:]
    root = Path(args.data)
    if (root/'progress.json').exists() and not (root/'data.json').exists():
        raise ValueError('data preparation is incomplete; finish it before training')
    manifest = json.loads((root/'data.json').read_text()) if (root/'data.json').exists() else {}
    if manifest.get('format') == 'weightlab-gpt2-data-v1' and manifest['vocab'] != c.vocab:
        raise ValueError('prepared GPT-2 data requires the matching 50257-token vocabulary')
    result = tuple(np.load(root/f'{s}.npy', mmap_mode='r', allow_pickle=False) for s in ('train','val'))
    for split, a in zip(('train','val'),result):
        if manifest.get('format') == 'weightlab-gpt2-data-v1' and (len(a) != manifest['splits'][split]['tokens'] or a.dtype != np.dtype('<u2')):
            raise ValueError(f'{split} differs from the prepared data manifest')
        if a.ndim != 1 or len(a) <= c.context or not np.issubdtype(a.dtype,np.integer):
            raise ValueError('expected one-dimensional integer token files longer than context')
        if int(a.min()) < 0 or int(a.max()) >= c.vocab:
            raise ValueError('token IDs outside configured vocabulary')
    return result


def batch(data, c, size, rng, device):
    starts = rng.integers(0, len(data)-c.context, size=size)
    a = torch.from_numpy(np.stack([np.asarray(data[i:i+c.context+1],dtype=np.int64) for i in starts])).to(device)
    return a[:,:-1], a[:,1:]


def loss_for(model,x,y,ablation="full"):
    logits = model(x,ablation=ablation)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]),y.reshape(-1))


def amp_context(device, amp):
    if isinstance(amp, bool):
        mode = 'bf16' if amp else 'fp32'
    else:
        mode = str(amp).lower()
    if mode == 'bf16':
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True)
    if mode == 'fp16':
        return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=True)
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=False)


@torch.no_grad()
def evaluate(model, data, args, device, amp, ablation="full"):
    model.eval()
    rng = np.random.default_rng(args.seed+999)
    losses = []
    for _ in range(args.eval_batches):
        x,y = batch(data,model.c,args.batch,rng,device)
        with amp_context(device,amp):
            losses.append(float(loss_for(model,x,y,ablation)))
    model.train()
    return float(np.mean(losses))


def save_model(model, path):
    torch.save({'config':asdict(model.c),'model':model.state_dict()},path)


def load_model(path, device):
    dev = resolve_device(device)
    ck = torch.load(path, map_location='cpu', weights_only=True)
    model = GPT(Config(**ck['config']))
    model.load_state_dict(ck['model'])
    return model.to(dev)


def train(args):
    configure_fp32_precision()
    device = resolve_device(args.device)
    amp_mode = resolve_amp_mode(device, args.amp)
    dev_info = device_info(device)
    manual_seed_all(args.seed, device)
    use_scaler = amp_mode == 'fp16' and device.type == 'cuda'
    scaler = (torch.amp.GradScaler('cuda', enabled=use_scaler)
              if hasattr(torch.amp, 'GradScaler')
              else torch.cuda.amp.GradScaler(enabled=use_scaler))
    if args.preset == 'gpt2-small':
        width, heads, layers, context = 768,12,12,1024
    else:
        width, heads, layers, context = 128,4,8,128
    c = Config(vocab=args.vocab, context=args.context or context, width=args.width or width,
               heads=args.heads or heads, layers=args.layers or layers, mode=args.mode,
               history=args.history,seeds=args.seeds,tile=args.tile,latent=args.latent,
               predictor_hidden=args.predictor_hidden,correction=args.correction,
               depth_key=args.depth_key,nonlinear_decoder=args.nonlinear_decoder,
               checkpoint_blocks=args.checkpoint_blocks,
               transition_norm=bool(getattr(args, 'transition_norm', False)),
               conv_kernel=int(getattr(args, 'conv_kernel', 0)),
               low_rank=int(getattr(args, 'low_rank', 0)),
               attn_low_rank=int(getattr(args, 'attn_low_rank', -1)),
               qkv_low_rank=int(getattr(args, 'qkv_low_rank', -1)),
               mlp_low_rank=int(getattr(args, 'mlp_low_rank', -1)),
               transition_layers=int(getattr(args, 'transition_layers', 2)),
               decoder_banks=int(getattr(args, 'decoder_banks', 1)),
               lora_alpha=float(getattr(args, 'lora_alpha', 0.0)),
               decoder_residual=str(getattr(args, 'decoder_residual', 'none') or 'none')).validate()
    if min(args.steps,args.batch,args.accum,args.eval_every,args.eval_batches) < 1:
        raise ValueError('steps, batch, accum and evaluation counts must be positive')
    tr, va = load_data(args,c)
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    model = GPT(c).to(device)
    counts = model.counts()
    param_groups, opt_groups_meta = build_optimizer_groups(model, args)
    print(json.dumps({'config':asdict(c),'counts':counts,'optimizer_groups':opt_groups_meta,
                      'device_info':dev_info,'amp_mode':amp_mode},indent=2),flush=True)
    manifest_path = Path(args.data)/'data.json' if not args.synthetic else None
    provenance = json.loads(manifest_path.read_text()) if manifest_path and manifest_path.exists() else None
    (root/'config.json').write_text(json.dumps({'model':asdict(c),'train':vars(args)|{'func':None},
        'counts':counts,'optimizer_groups':opt_groups_meta,
        'resolved_amp':amp_mode,'device_info':dev_info,
        'data_provenance':provenance,'train_data_tokens':len(tr),'val_data_tokens':len(va),
        'sampling':'uniform random windows with replacement'},indent=2,default=str))
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed+123)
    reset_peak_memory_stats(device)
    synchronize(device)
    start = time.perf_counter()
    warmup = min(args.warmup,max(0,args.steps-1))
    skip_nonfinite = bool(getattr(args, 'skip_nonfinite_grads', False))
    skipped_nonfinite_steps = 0
    consecutive_nonfinite = 0
    max_consecutive_nonfinite = 25
    last = None
    best = float('inf')
    with (root/'metrics.jsonl').open('w') as log:
        for step in range(1,args.steps+1):
            if warmup and step <= warmup:
                mult = step/warmup
            else:
                progress = (step-warmup-1)/max(1,args.steps-warmup-1)
                mult = .1+.9*(1+math.cos(math.pi*progress))/2
            lr = args.lr*mult
            for group in optimizer.param_groups:
                group['lr'] = group['base_lr']*mult
            optimizer.zero_grad(set_to_none=True)
            ls = 0.
            nonfinite_batch = False
            for _ in range(args.accum):
                x,y = batch(tr,c,args.batch,rng,device)
                with amp_context(device,amp_mode):
                    loss = loss_for(model,x,y)
                if not torch.isfinite(loss):
                    if not skip_nonfinite:
                        raise RuntimeError(f'nonfinite loss at step {step}')
                    nonfinite_batch = True
                    break
                scaled = loss/args.accum
                if scaler.is_enabled():
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                ls += float(loss.detach())/args.accum
            if nonfinite_batch:
                grad_norm = float('nan')
                skipped_nonfinite_steps += 1
                consecutive_nonfinite += 1
                optimizer.zero_grad(set_to_none=True)
                if consecutive_nonfinite >= max_consecutive_nonfinite:
                    raise RuntimeError(f'{consecutive_nonfinite} consecutive nonfinite steps at step {step}')
            elif scaler.is_enabled():
                scaler.unscale_(optimizer)
                grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(),args.clip))
                if not math.isfinite(grad_norm):
                    skipped_nonfinite_steps += 1
                    consecutive_nonfinite += 1
                    if skip_nonfinite and consecutive_nonfinite >= max_consecutive_nonfinite:
                        raise RuntimeError(f'{consecutive_nonfinite} consecutive nonfinite grad steps at step {step}')
                else:
                    consecutive_nonfinite = 0
                scaler.step(optimizer)
                scaler.update()
            else:
                grad_norm = float(nn.utils.clip_grad_norm_(
                    model.parameters(),args.clip,error_if_nonfinite=not skip_nonfinite))
                if math.isfinite(grad_norm):
                    consecutive_nonfinite = 0
                    optimizer.step()
                else:
                    skipped_nonfinite_steps += 1
                    consecutive_nonfinite += 1
                    optimizer.zero_grad(set_to_none=True)
                    if consecutive_nonfinite >= max_consecutive_nonfinite:
                        raise RuntimeError(f'{consecutive_nonfinite} consecutive nonfinite grad steps at step {step}')
            if step==1 or step%args.eval_every==0 or step==args.steps:
                nll = evaluate(model,va,args,device,amp_mode)
                synchronize(device)
                elapsed = time.perf_counter()-start
                last = dict(step=step,tokens=step*args.accum*args.batch*c.context,train_nll=ls,
                            val_nll=nll,val_ppl=math.exp(min(nll,80)),lr=lr,grad_norm=grad_norm,
                            skipped_nonfinite_steps=skipped_nonfinite_steps,
                            elapsed_s=elapsed,wall_tokens_per_s=step*args.accum*args.batch*c.context/elapsed,
                            peak_cuda_bytes=max_memory_allocated(device))
                print(json.dumps(last),flush=True)
                log.write(json.dumps(last)+'\n'); log.flush()
                if nll < best:
                    best = nll
                    save_model(model,root/'best.pt')
    save_model(model,root/'final.pt')
    (root/'depth_stats.json').write_text(json.dumps(model.depth_stats(),indent=2))
    ablations = {}
    if args.ablate and c.mode in ('weight','latent'):
        for name in ('full','last-only','zero','reverse-older'):
            ablations[name] = evaluate(model,va,args,device,amp_mode,name)
        (root/'history_ablations.json').write_text(json.dumps(ablations,indent=2))
    (root/'summary.json').write_text(json.dumps({'config':asdict(c),'counts':counts,
        'optimizer_groups':opt_groups_meta,'last':last,
        'skipped_nonfinite_steps':skipped_nonfinite_steps,
        'amp_mode':amp_mode,'device_info':dev_info,
        'best_val_nll':best,'checkpoint_bytes':(root/'final.pt').stat().st_size,
        'synthetic':args.synthetic,'history_ablations_nll':ablations},indent=2))


def prepare(args):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('gpt2')
    root=Path(args.out); root.mkdir(parents=True,exist_ok=False)
    def encode(texts, split):
        # Separate splits; concatenate documents with EOS, never split token windows across train/val.
        tokens=[]
        for text in texts:
            if text.strip():
                tokens.extend(tokenizer.encode(text, add_special_tokens=False, verbose=False))
                tokens.append(tokenizer.eos_token_id)
        if len(tokens)<2:
            raise ValueError(f'empty {split} data')
        np.save(root/f'{split}.npy',np.asarray(tokens,dtype=np.uint16),allow_pickle=False)
        print(split,len(tokens))
    if args.wikitext:
        from datasets import load_dataset
        ds = load_dataset('wikitext',args.wikitext)
        for split,source in [('train','train'),('val','validation')]:
            encode(ds[source]['text'],split)
    else:
        encode(Path(args.train_text).read_text().splitlines(),'train')
        encode(Path(args.val_text).read_text().splitlines(),'val')
    (root/'data.json').write_text(json.dumps({'tokenizer':'gpt2','vocab':len(tokenizer),'source':args.wikitext or 'local text'},indent=2))


@torch.no_grad()
def evaluate_full(args):
    """Deterministic NLL over every non-overlapping context window of the validation split."""
    device = resolve_device(args.device)
    model = load_model(args.checkpoint, device).eval()
    c = model.c
    root = Path(args.data)
    val = np.load(root/'val.npy', mmap_mode='r', allow_pickle=False)
    n_windows = (len(val) - 1) // c.context
    if args.max_tokens:
        n_windows = min(n_windows, max(1, args.max_tokens // c.context))
    if n_windows < 1:
        raise ValueError('validation split shorter than one context window')
    amp_mode = resolve_amp_mode(device, args.amp)
    total, count = 0.0, 0
    for start in range(0, n_windows, args.batch):
        idx = range(start, min(n_windows, start + args.batch))
        a = torch.from_numpy(np.stack([np.asarray(val[i*c.context:i*c.context+c.context+1], dtype=np.int64)
                                       for i in idx])).to(device)
        with amp_context(device, amp_mode):
            logits = model(a[:, :-1])
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), a[:, 1:].reshape(-1), reduction='sum')
        total += float(loss)
        count += a[:, 1:].numel()
    nll = total / count
    result = dict(checkpoint=str(args.checkpoint), data=str(root), context=c.context, windows=n_windows,
                  tokens=count, val_nll=nll, val_ppl=math.exp(min(nll, 80)), amp_mode=amp_mode,
                  stored_block_params=model.counts()['stored_blocks'],
                  block_parameter_ratio=model.counts()['block_parameter_ratio'])
    out = Path(args.out) if args.out else Path(args.checkpoint).parent/'full_val.json'
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


def export(args):
    model = load_model(args.checkpoint,torch.device('cpu')).eval()
    dense = model.materialize().eval()
    rng = torch.Generator().manual_seed(0)
    ids = torch.randint(model.c.vocab,(1,min(16,model.c.context)),generator=rng)
    with torch.no_grad():
        a,b = model(ids),dense(ids)
    torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-4)
    path=Path(args.out)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    save_model(dense,path)
    print(json.dumps({'max_logit_difference':float((a-b).abs().max()),'dense_counts':dense.counts()}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='cmd',required=True)
    t=sub.add_parser('train'); t.set_defaults(func=train)
    t.add_argument('--out',required=True)
    data=t.add_mutually_exclusive_group(required=True)
    data.add_argument('--data'); data.add_argument('--synthetic',action='store_true')
    t.add_argument('--preset',choices=['tiny','gpt2-small'],default='tiny')
    t.add_argument('--mode',choices=['dense','tied','independent','weight','latent'],default='latent')
    t.add_argument('--device',default='auto'); t.add_argument('--amp',choices=['auto','fp32','bf16','fp16'],default='auto')
    for k,v in dict(vocab=50257,context=0,width=0,heads=0,layers=0,history=2,seeds=1,tile=64,latent=8,
                    predictor_hidden=32,correction=0,conv_kernel=0,low_rank=0,
                    attn_low_rank=-1,qkv_low_rank=-1,mlp_low_rank=-1,transition_layers=2,
                    decoder_banks=1,
                    steps=1000,batch=2,accum=1,eval_every=100,
                    eval_batches=8,warmup=100,seed=1234).items():
        t.add_argument('--'+k.replace('_','-'),type=int,default=v)
    for k,v in dict(lr=3e-4,generator_lr=0.,transition_lr=0.,low_rank_lr=0.,
                    weight_decay=.01,generator_weight_decay=-1.,transition_weight_decay=-1.,
                    low_rank_weight_decay=-1.,lora_alpha=0.,clip=1.).items():
        t.add_argument('--'+k.replace('_','-'),type=float,default=v)
    t.add_argument('--decoder-residual',choices=['none','all','attn','mlp','qkv','out_attn'],default='none')
    for k in ('depth_key','nonlinear_decoder','transition_norm','checkpoint_blocks',
              'scale_matched_wd','skip_nonfinite_grads','ablate'):
        t.add_argument('--'+k.replace('_','-'),action='store_true')
    d=sub.add_parser('prepare'); d.set_defaults(func=prepare)
    d.add_argument('--out',required=True)
    g=d.add_mutually_exclusive_group(required=True)
    g.add_argument('--wikitext',choices=['wikitext-2-raw-v1','wikitext-103-raw-v1'])
    g.add_argument('--train-text'); d.add_argument('--val-text')
    e=sub.add_parser('export'); e.set_defaults(func=export)
    e.add_argument('--checkpoint',required=True); e.add_argument('--out',required=True)
    v=sub.add_parser('evaluate', help='NLL over the full validation split (non-overlapping windows)')
    v.set_defaults(func=evaluate_full)
    v.add_argument('--checkpoint',required=True); v.add_argument('--data',required=True)
    v.add_argument('--out',help='JSON output path (default: <checkpoint dir>/full_val.json)')
    v.add_argument('--batch',type=int,default=32); v.add_argument('--device',default='auto')
    v.add_argument('--amp',choices=['auto','fp32','bf16','fp16'],default='auto')
    v.add_argument('--max-tokens',type=int,default=0,help='limit evaluated targets (0 = whole split)')
    args=p.parse_args()
    if args.cmd=='prepare' and args.train_text and not args.val_text:
        p.error('--train-text requires --val-text')
    args.func(args)


if __name__=='__main__':
    main()
