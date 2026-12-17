"""Standalone, dependency-free PyTorch reference implementation of DAWG.

Implements the Depth-Autoregressive Weight-Generating Transformer (DAWG) without
monkey-patching or internal package dependencies (requires only PyTorch >= 2.0):

  1. Block weight generation across depth (`TensorSpec`, `TensorFamilyGenerator`,
     `DAWGStackGenerator`) with 2D Latin-square decoder banks, zero-initialized
     per-tile local MLP refinement, depth-keyed residual transitions, and
     per-layer low-rank adapters.
  2. Whole-model embedding compression (`FactorizedEmbedding` with two-stage
     zero-buffer inference and `TiledPositionEmbedding`).
  3. Presets and reference models for both GPT-2 (`gpt_block_specs`, `DAWGGPTModel`)
     and modern `RMSNorm + RoPE + GQA + SwiGLU` transformers (`llama_block_specs`,
     `DAWGLlamaModel`), including per-layer activation checkpointing for training
     and Section 10 cached-code + factored-adapter execution for inference.
  4. Four-group decoupled AdamW parameter builder (`dawg_optimizer_groups`).

Run the built-in verification suite (exact paper parameter counts, training vs.
cached-inference numerical equivalence, and GQA/RoPE/SwiGLU backward step):

    python3 -m weightlab.standalone_dawg
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

__all__ = [
    'TensorSpec',
    'gpt_block_specs',
    'llama_block_specs',
    'compute_bank_indices',
    'LocalTileMLP',
    'TensorFamilyGenerator',
    'DAWGStackGenerator',
    'FactorizedEmbedding',
    'TiledPositionEmbedding',
    'RMSNorm',
    'DAWGGPTModel',
    'DAWGLlamaModel',
    'dawg_optimizer_groups',
]


@dataclass(frozen=True)
class TensorSpec:
    """Shape, scaling, and adapter policy for one repeated block tensor family.

    Generated tensors follow:
        W^(l) = (decode(z_tilde^(l)) + lora_scale * U^(l) @ V^(l)^T) * scale + offset
    where `offset = 1.0` centers norm gain vectors around identity and
    `scale = 0.02 / sqrt(2 * layers)` scales residual-stream output projections.
    """
    shape: tuple[int, ...]
    scale: float = 0.02
    offset: float = 0.0
    low_rank: int = 0
    decoder_residual: bool = False

    @property
    def is_matrix(self) -> bool:
        return len(self.shape) == 2

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


def gpt_block_specs(
    width: int,
    layers: int,
    *,
    low_rank: int = 16,
    qkv_low_rank: int | None = None,
    attn_low_rank: int | None = None,
    mlp_low_rank: int | None = None,
    decoder_residual: str = 'none',
) -> dict[str, TensorSpec]:
    """12-family Pre-LN GPT block specification matching the paper's 24-layer backbone."""
    if decoder_residual not in ('none', 'all', 'attn', 'mlp', 'qkv', 'out_attn'):
        raise ValueError(f'Unsupported decoder_residual={decoder_residual!r}')
    residual_scale = 0.02 / math.sqrt(2 * layers)
    r_attn = low_rank if attn_low_rank is None else attn_low_rank
    r_qkv = r_attn if qkv_low_rank is None else qkv_low_rank
    r_mlp = low_rank if mlp_low_rank is None else mlp_low_rank

    def has_res(name: str) -> bool:
        if decoder_residual == 'all':
            return True
        if decoder_residual == 'attn':
            return name in ('qkv_w', 'attn_w')
        if decoder_residual == 'mlp':
            return name in ('up_w', 'down_w')
        if decoder_residual == 'qkv':
            return name == 'qkv_w'
        if decoder_residual == 'out_attn':
            return name == 'attn_w'
        return False

    return {
        'ln1_w': TensorSpec((width,), 0.02, 1.0),
        'ln1_b': TensorSpec((width,), 0.02, 0.0),
        'qkv_w': TensorSpec((3 * width, width), 0.02, 0.0, r_qkv, has_res('qkv_w')),
        'qkv_b': TensorSpec((3 * width,), 0.02, 0.0),
        'attn_w': TensorSpec((width, width), residual_scale, 0.0, r_attn, has_res('attn_w')),
        'attn_b': TensorSpec((width,), 0.02, 0.0),
        'ln2_w': TensorSpec((width,), 0.02, 1.0),
        'ln2_b': TensorSpec((width,), 0.02, 0.0),
        'up_w': TensorSpec((4 * width, width), 0.02, 0.0, r_mlp, has_res('up_w')),
        'up_b': TensorSpec((4 * width,), 0.02, 0.0),
        'down_w': TensorSpec((width, 4 * width), residual_scale, 0.0, r_mlp, has_res('down_w')),
        'down_b': TensorSpec((width,), 0.02, 0.0),
    }


def llama_block_specs(
    width: int,
    layers: int,
    *,
    heads: int,
    kv_heads: int | None = None,
    intermediate_size: int | None = None,
    head_dim: int | None = None,
    low_rank: int = 16,
    attn_low_rank: int | None = None,
    mlp_low_rank: int | None = None,
    decoder_residual: str = 'none',
) -> dict[str, TensorSpec]:
    """9-family modern transformer block specification (RMSNorm + RoPE + GQA + SwiGLU)."""
    if decoder_residual not in ('none', 'all', 'attn', 'mlp'):
        raise ValueError(f'Unsupported decoder_residual={decoder_residual!r}')
    kv_h = heads if kv_heads is None else kv_heads
    if heads < 1 or kv_h < 1 or heads % kv_h != 0:
        raise ValueError('heads must be a positive multiple of kv_heads')
    hd = (width // heads) if head_dim is None else head_dim
    if intermediate_size is None:
        # Standard SwiGLU ~8/3 width rounded to a multiple of 64 so every row tiles cleanly.
        intermediate_size = ((int(8 * width / 3) + 63) // 64) * 64

    residual_scale = 0.02 / math.sqrt(2 * layers)
    r_attn = low_rank if attn_low_rank is None else attn_low_rank
    r_mlp = low_rank if mlp_low_rank is None else mlp_low_rank
    attn_res = decoder_residual in ('all', 'attn')
    mlp_res = decoder_residual in ('all', 'mlp')

    return {
        'attn_norm': TensorSpec((width,), 0.02, 1.0),
        'q_proj': TensorSpec((heads * hd, width), 0.02, 0.0, r_attn, attn_res),
        'k_proj': TensorSpec((kv_h * hd, width), 0.02, 0.0, r_attn, attn_res),
        'v_proj': TensorSpec((kv_h * hd, width), 0.02, 0.0, r_attn, attn_res),
        'o_proj': TensorSpec((width, heads * hd), residual_scale, 0.0, r_attn, attn_res),
        'ffn_norm': TensorSpec((width,), 0.02, 1.0),
        'gate_proj': TensorSpec((intermediate_size, width), 0.02, 0.0, r_mlp, mlp_res),
        'up_proj': TensorSpec((intermediate_size, width), 0.02, 0.0, r_mlp, mlp_res),
        'down_proj': TensorSpec((width, intermediate_size), residual_scale, 0.0, r_mlp, mlp_res),
    }


def compute_bank_indices(
    blocks: int,
    tile: int,
    shape: tuple[int, ...],
    n_banks: int,
) -> torch.Tensor:
    """Assign each 1D tile `k` to a decoder bank via a 2D cyclic Latin-square schedule.

    When `shape = (rows, cols)` has `cols` divisible by `tile`, tile `(row_i, col_j)` uses
    bank `(row_i + col_j) % n_banks` so every matrix row and every `tile`-column vertical
    strip cycles across all `n_banks` decoder subspaces (raising the decoded rank ceiling
    from `d * cols / tile` to `min(rows, cols, n_banks * d * cols / tile)`).
    """
    with torch.device('cpu'):
        k = torch.arange(blocks, dtype=torch.long)
        if n_banks <= 1:
            return torch.zeros_like(k)
        if len(shape) == 2 and shape[1] % tile == 0:
            cols_in_tiles = shape[1] // tile
            return ((k // cols_in_tiles) + (k % cols_in_tiles)) % n_banks
        return k % n_banks


class LocalTileMLP(nn.Module):
    """Zero-initialized shared residual MLP applied independently to each tile code."""

    def __init__(self, latent: int, hidden: int = 32, depth: int = 1):
        super().__init__()
        if hidden < 1 or depth < 1:
            raise ValueError('LocalTileMLP requires positive hidden width and depth')
        self.project = nn.Linear(latent, hidden, bias=False)
        self.hidden = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(depth - 1))
        self.out = nn.Linear(hidden, latent, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.project(z))
        for layer in self.hidden:
            h = F.gelu(layer(h))
        return z + self.out(h)


class TensorFamilyGenerator(nn.Module):
    """Shared depth transition, optional local tile MLP, decoder banks, and per-layer adapters."""

    def __init__(
        self,
        spec: TensorSpec,
        *,
        layers: int,
        tile: int = 64,
        latent: int = 8,
        decoder_banks: int = 8,
        predictor_hidden: int = 256,
        transition_layers: int = 2,
        depth_key: bool = True,
        local_mlp_hidden: int = 32,
        local_mlp_depth: int = 1,
        lora_alpha: float = 0.0,
    ):
        super().__init__()
        if layers < 2:
            raise ValueError('DAWG requires at least 2 layers')
        if transition_layers < 2:
            raise ValueError('transition_layers must be >= 2')
        self.spec = spec
        self.layers = layers
        self.tile = tile
        self.latent = latent
        self.depth_key = depth_key
        self.count = spec.numel
        self.blocks = (self.count + tile - 1) // tile
        self.lora_scale = (
            float(lora_alpha) / float(spec.low_rank)
            if (lora_alpha > 0.0 and spec.low_rank > 0)
            else 1.0
        )

        # Layer-0 tile codes: standard normal for 2D matrices, zero for 1D norm/bias vectors.
        self.seed = nn.Parameter(torch.empty(1, self.blocks, latent))
        with torch.no_grad():
            if spec.is_matrix:
                self.seed.normal_()
            else:
                self.seed.zero_()

        self.eff_decoder_banks = (
            min(decoder_banks, self.blocks)
            if (decoder_banks > 1 and spec.is_matrix)
            else 1
        )
        if self.eff_decoder_banks == 1:
            self.decoder = nn.Linear(latent, tile, bias=False)
            nn.init.normal_(self.decoder.weight, std=1.0 / math.sqrt(latent))
            self.balanced_banks = False
            self.can_project_latent = bool(spec.is_matrix and (spec.shape[1] % tile == 0))
        else:
            m = self.eff_decoder_banks
            self.decoder_banks = nn.Parameter(torch.empty(m, tile, latent))
            nn.init.normal_(self.decoder_banks, std=1.0 / math.sqrt(latent))
            b_idx_cpu = compute_bank_indices(self.blocks, tile, spec.shape, m)
            with torch.device('cpu'):
                perm_cpu = torch.argsort(b_idx_cpu, stable=True)
                inv_perm_cpu = torch.argsort(perm_cpu)
                counts = torch.bincount(b_idx_cpu, minlength=m)
                self.balanced_banks = bool(
                    (self.blocks % m == 0) and bool((counts == (self.blocks // m)).all())
                )
                self.can_project_latent = bool(
                    spec.is_matrix
                    and self.balanced_banks
                    and (spec.shape[0] % m == 0)
                    and (spec.shape[1] % tile == 0)
                )
                if self.can_project_latent:
                    strips = spec.shape[1] // tile
                    s_cpu = torch.arange(strips, dtype=torch.long).unsqueeze(0)
                    r0_cpu = torch.arange(m, dtype=torch.long).unsqueeze(1)
                    b_sched_cpu = (r0_cpu + s_cpu) % m
                    flat_gather_cpu = (s_cpu * m + b_sched_cpu).reshape(-1)
            dev = self.decoder_banks.device
            self.register_buffer('bank_idx', b_idx_cpu.to(dev), persistent=False)
            self.register_buffer('bank_perm', perm_cpu.to(dev), persistent=False)
            self.register_buffer('bank_inv_perm', inv_perm_cpu.to(dev), persistent=False)
            if self.can_project_latent:
                self.register_buffer(
                    'latent_bank_gather', flat_gather_cpu.to(dev), persistent=False
                )

        if spec.decoder_residual and spec.is_matrix:
            if self.eff_decoder_banks == 1:
                self.decoder_residual = nn.Parameter(torch.zeros(layers, tile, latent))
            else:
                self.decoder_residual = nn.Parameter(
                    torch.zeros(layers, self.eff_decoder_banks, tile, latent)
                )

        if spec.low_rank > 0 and spec.is_matrix:
            rows, cols = spec.shape
            self.low_rank_u = nn.Parameter(torch.empty(layers, rows, spec.low_rank))
            self.low_rank_v = nn.Parameter(torch.zeros(layers, cols, spec.low_rank))
            nn.init.normal_(self.low_rank_u, std=1.0 / math.sqrt(spec.low_rank))

        in_dim = latent + int(depth_key)
        mlp: list[nn.Module] = [nn.Linear(in_dim, predictor_hidden), nn.GELU(approximate='tanh')]
        for _ in range(transition_layers - 2):
            mlp.extend([nn.Linear(predictor_hidden, predictor_hidden), nn.GELU(approximate='tanh')])
        mlp.append(nn.Linear(predictor_hidden, latent))
        self.transition = nn.Sequential(*mlp)
        nn.init.normal_(self.transition[-1].weight, std=0.05 / math.sqrt(predictor_hidden))
        nn.init.zeros_(self.transition[-1].bias)

        if local_mlp_hidden > 0 and spec.is_matrix:
            self.local_mlp = LocalTileMLP(latent, local_mlp_hidden, local_mlp_depth)

    def _apply_banks(self, z: torch.Tensor, bank_weights: torch.Tensor) -> torch.Tensor:
        m, out_dim, in_dim = bank_weights.shape
        if self.balanced_banks:
            grouped = z.index_select(0, self.bank_perm).reshape(m, self.blocks // m, in_dim)
            out = torch.bmm(grouped, bank_weights.transpose(1, 2))
            return out.reshape(self.blocks, out_dim).index_select(0, self.bank_inv_perm)
        out = z.new_empty(self.blocks, out_dim)
        for b_id in range(m):
            idx = (self.bank_idx == b_id).nonzero(as_tuple=True)[0]
            if idx.numel():
                out.index_copy_(0, idx, F.linear(z.index_select(0, idx), bank_weights[b_id]))
        return out

    def advance_state(
        self,
        layer: int,
        prev_state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance recurrent tile codes to `layer`, returning `(z_tilde, z_recurrent)`."""
        if layer == 0:
            z = self.seed[0]
        else:
            if prev_state is None:
                raise ValueError(f'prev_state is required for layer={layer}')
            h_in = prev_state
            if self.depth_key:
                key = prev_state.new_full((self.blocks, 1), layer / max(1, self.layers - 1))
                h_in = torch.cat((h_in, key), dim=-1)
            z = prev_state + self.transition(h_in)
        z_tilde = self.local_mlp(z) if hasattr(self, 'local_mlp') else z
        return z_tilde, z

    def decode_from_refined(
        self,
        layer: int,
        z_tilde: torch.Tensor,
        *,
        include_lora: bool = True,
    ) -> torch.Tensor:
        """Decode refined codes `z_tilde` into the full-shape tensor for `layer`."""
        if self.eff_decoder_banks == 1:
            dec_w = (
                self.decoder.weight + self.decoder_residual[layer]
                if hasattr(self, 'decoder_residual')
                else self.decoder.weight
            )
            tiles = F.linear(z_tilde, dec_w)
        else:
            dec_b = (
                self.decoder_banks + self.decoder_residual[layer]
                if hasattr(self, 'decoder_residual')
                else self.decoder_banks
            )
            tiles = self._apply_banks(z_tilde, dec_b)

        value = tiles.reshape(-1)[:self.count].reshape(self.spec.shape)
        if include_lora and hasattr(self, 'low_rank_u'):
            delta = self.low_rank_u[layer] @ self.low_rank_v[layer].T
            if self.lora_scale != 1.0:
                delta = delta * self.lora_scale
            value = value + delta
        if not self.spec.is_matrix:
            value = value.to(self.seed.dtype)
        return value * self.spec.scale + self.spec.offset

    def apply_lora(self, x: torch.Tensor, layer: int) -> torch.Tensor | None:
        """Evaluate the per-layer low-rank adapter in factored form `(x @ V) @ U^T`."""
        if not hasattr(self, 'low_rank_u'):
            return None
        eff_scale = self.spec.scale * self.lora_scale
        u = self.low_rank_u[layer].to(x.dtype)
        v = self.low_rank_v[layer].to(x.dtype)
        return ((x @ v) @ u.T) * eff_scale

    def pack_refined_for_latent(self, z_tilde: torch.Tensor) -> torch.Tensor:
        """Pack `[blocks, d]` refined codes for zero-materialization bank-projected GEMV/GEMM."""
        if not self.can_project_latent:
            return z_tilde
        rows, cols = self.spec.shape
        strips_d = (cols // self.tile) * self.latent
        if self.eff_decoder_banks == 1:
            return z_tilde.reshape(rows, strips_d).contiguous()
        m = self.eff_decoder_banks
        return z_tilde.reshape(rows // m, m, strips_d).permute(1, 0, 2).contiguous()

    def linear_from_refined(
        self,
        x: torch.Tensor,
        layer: int,
        z_cached: torch.Tensor,
        *,
        prepacked: bool = False,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate `x @ W^(l)^T + bias` directly in latent space without materializing 64-weight tiles.

        By associating `(z_{i,s} D_{b(i,s)}^T) x_s = z_{i,s} (D_{b(i,s)}^T x_s)`, each `tile`-feature
        input strip is projected through the `M` tiny `tile x d` banks once, and rows sharing residue
        `i % M` execute a single `d / tile`-compressed batched matmul (`5.49x` fewer block MACs/token
        than dense at `355M d=8`, `7.02x` fewer at `7B/8B d=8`, and zero block-weight scratch RAM).
        """
        if not self.can_project_latent:
            w_base = self.decode_from_refined(layer, z_cached, include_lora=False)
            y = F.linear(x, w_base.to(x.dtype), None if bias is None else bias.to(x.dtype))
            lora_out = self.apply_lora(x, layer)
            return y if lora_out is None else (y + lora_out)

        rows, cols = self.spec.shape
        strips = cols // self.tile
        d = self.latent
        z_packed = (
            z_cached.to(x.dtype)
            if prepacked
            else self.pack_refined_for_latent(z_cached).to(x.dtype)
        )

        if self.eff_decoder_banks == 1:
            dec_w = (
                self.decoder.weight + self.decoder_residual[layer]
                if hasattr(self, 'decoder_residual')
                else self.decoder.weight
            ).to(x.dtype)
            x_proj = (x.reshape(-1, self.tile) @ dec_w).reshape(*x.shape[:-1], strips * d)
            y = F.linear(x_proj, z_packed) * self.spec.scale
        else:
            m = self.eff_decoder_banks
            dec_b = (
                self.decoder_banks + self.decoder_residual[layer]
                if hasattr(self, 'decoder_residual')
                else self.decoder_banks
            ).to(x.dtype)
            dec_flat = dec_b.permute(1, 0, 2).reshape(self.tile, m * d)
            x_banks = (x.reshape(-1, self.tile) @ dec_flat).reshape(-1, strips * m, d)
            x_grouped = (
                x_banks.index_select(1, self.latent_bank_gather)
                .reshape(-1, m, strips * d)
                .transpose(0, 1)
            )
            y = (
                torch.bmm(x_grouped, z_packed.transpose(1, 2))
                .permute(1, 2, 0)
                .reshape(*x.shape[:-1], rows)
                * self.spec.scale
            )

        if self.spec.offset != 0.0:
            y = y + self.spec.offset
        lora_out = self.apply_lora(x, layer)
        if lora_out is not None:
            y = y + lora_out
        if bias is not None:
            y = y + bias.to(x.dtype)
        return y

    def forward(
        self,
        layer: int,
        prev_state: torch.Tensor | None = None,
        *,
        include_lora: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_tilde, next_state = self.advance_state(layer, prev_state)
        return self.decode_from_refined(layer, z_tilde, include_lora=include_lora), next_state


class DAWGStackGenerator(nn.Module):
    """Generates all block tensors across an `L`-layer transformer stack."""

    def __init__(
        self,
        specs: dict[str, TensorSpec],
        *,
        layers: int,
        tile: int = 64,
        latent: int = 8,
        decoder_banks: int = 8,
        predictor_hidden: int = 256,
        transition_layers: int = 2,
        depth_key: bool = True,
        local_mlp_hidden: int = 32,
        local_mlp_depth: int = 1,
        lora_alpha: float = 0.0,
    ):
        super().__init__()
        self.specs = dict(specs)
        self.family_names = tuple(self.specs.keys())
        self.layers = layers
        self.tile = tile
        self.latent = latent
        self.generators = nn.ModuleDict({
            name: TensorFamilyGenerator(
                spec,
                layers=layers,
                tile=tile,
                latent=latent,
                decoder_banks=decoder_banks,
                predictor_hidden=predictor_hidden,
                transition_layers=transition_layers,
                depth_key=depth_key,
                local_mlp_hidden=local_mlp_hidden,
                local_mlp_depth=local_mlp_depth,
                lora_alpha=lora_alpha,
            )
            for name, spec in self.specs.items()
        })

    def generate_layer(
        self,
        layer: int,
        state: dict[str, torch.Tensor] | None = None,
        *,
        include_lora: bool = True,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Generate all tensors for `layer` and return `(layer_params, next_state)`."""
        params: dict[str, torch.Tensor] = {}
        next_state: dict[str, torch.Tensor] = {}
        for name in self.family_names:
            prev = None if state is None else state[name]
            params[name], next_state[name] = self.generators[name](
                layer, prev, include_lora=include_lora
            )
        return params, next_state

    def forward_blocks(
        self,
        x: torch.Tensor,
        block_fn: Callable[[torch.Tensor, dict[str, torch.Tensor], int], torch.Tensor],
        *,
        checkpoint_blocks: bool = True,
    ) -> torch.Tensor:
        """Execute `layers` blocks sequentially, optionally activation-checkpointing each layer.

        Checkpointing each `(generate_layer + block_fn)` step prevents autograd from
        retaining all `L` materialized dense weight matrices simultaneously during training.
        """
        use_ckpt = checkpoint_blocks and self.training and torch.is_grad_enabled()
        if not use_ckpt:
            state: dict[str, torch.Tensor] | None = None
            for layer in range(self.layers):
                params, state = self.generate_layer(layer, state)
                x = block_fn(x, params, layer)
            return x

        # Pass flat tensor tuples into `checkpoint(..., use_reentrant=False)` for compatibility
        # across PyTorch 2.0+.
        state_tuple: tuple[torch.Tensor, ...] = ()
        for layer in range(self.layers):
            def _step(h: torch.Tensor, *prev_tensors: torch.Tensor, _layer: int = layer):
                prev_dict = (
                    None
                    if _layer == 0
                    else dict(zip(self.family_names, prev_tensors))
                )
                p, next_dict = self.generate_layer(_layer, prev_dict)
                out = block_fn(h, p, _layer)
                return (out, *(next_dict[k] for k in self.family_names))

            res = checkpoint(_step, x, *state_tuple, use_reentrant=False)
            x = res[0]
            state_tuple = res[1:]
        return x

    @torch.no_grad()
    def precompute_refined_codes(self) -> dict[str, torch.Tensor]:
        """Precompute refined codes `z_tilde^(l)` across all layers (Section 10 inference cache).

        Caching `z_tilde^(l)` eliminates all transition and local-MLP MACs during generation
        (a 93.3% reduction in weight-generation MACs at `d = 8`). Pairing cached `z_tilde^(l)`
        with `linear_from_refined` (or `prepare_latent_cache`) further avoids decoding 64-weight
        tiles at runtime via `(z_tilde D_b^T) x = z_tilde (D_b^T x)`.
        """
        cache: dict[str, torch.Tensor] = {}
        for name in self.family_names:
            gen = self.generators[name]
            per_layer: list[torch.Tensor] = []
            state: torch.Tensor | None = None
            for layer in range(self.layers):
                z_tilde, state = gen.advance_state(layer, state)
                per_layer.append(z_tilde)
            cache[name] = torch.stack(per_layer, dim=0)
        return cache

    @torch.no_grad()
    def prepare_latent_cache(self) -> dict[str, torch.Tensor]:
        """Pre-pack 2D refined codes for bank-projected GEMV/GEMM and pre-decode 1D norm/bias vectors.

        Eliminates runtime transitions, local MLPs, 1D scalar decoding, 2D tile materialization,
        and single-block `[rows, cols]` weight scratch buffers.
        """
        cache: dict[str, torch.Tensor] = {'__prepacked__': torch.tensor(True)}
        for name in self.family_names:
            gen = self.generators[name]
            per_layer: list[torch.Tensor] = []
            state: torch.Tensor | None = None
            for layer in range(self.layers):
                z_tilde, state = gen.advance_state(layer, state)
                if gen.spec.is_matrix:
                    per_layer.append(gen.pack_refined_for_latent(z_tilde))
                else:
                    per_layer.append(gen.decode_from_refined(layer, z_tilde, include_lora=True))
            cache[name] = torch.stack(per_layer, dim=0)
        return cache

    def vector_from_cache(
        self,
        family: str,
        layer: int,
        cache: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Fetch a 1D norm/bias vector from either `prepare_latent_cache` or `precompute_refined_codes`."""
        if '__prepacked__' in cache:
            return cache[family][layer]
        return self.generators[family].decode_from_refined(
            layer, cache[family][layer], include_lora=True
        )

    def linear_from_refined(
        self,
        x: torch.Tensor,
        family: str,
        layer: int,
        cache: dict[str, torch.Tensor],
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply 2D family `family` directly from cached `z_tilde` without materializing tiles."""
        return self.generators[family].linear_from_refined(
            x,
            layer,
            cache[family][layer],
            prepacked=('__prepacked__' in cache),
            bias=bias,
        )

    def decode_cached_layer(
        self,
        layer: int,
        cache: dict[str, torch.Tensor],
        *,
        include_lora: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Decode block `layer` directly from precomputed `z_tilde` codes."""
        return {
            name: self.generators[name].decode_from_refined(
                layer, cache[name][layer], include_lora=include_lora
            )
            for name in self.family_names
        }

    def linear_cached(
        self,
        x: torch.Tensor,
        weight_base: torch.Tensor,
        family: str,
        layer: int,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply bank-decoded `weight_base` plus factored `(x @ V) @ U^T` without forming `U @ V^T`."""
        y = F.linear(x, weight_base.to(x.dtype), None if bias is None else bias.to(x.dtype))
        lora_out = self.generators[family].apply_lora(x, layer)
        return y if lora_out is None else (y + lora_out)

    @torch.no_grad()
    def materialize_all(self) -> list[dict[str, torch.Tensor]]:
        """Materialize all `L` blocks into standard dense tensors."""
        blocks: list[dict[str, torch.Tensor]] = []
        state: dict[str, torch.Tensor] | None = None
        for layer in range(self.layers):
            params, state = self.generate_layer(layer, state, include_lora=True)
            blocks.append(params)
        return blocks

    def parameter_breakdown(self) -> dict[str, int | float]:
        """Exact parameter accounting across DAWG block components."""
        dense_blocks = sum(s.numel for s in self.specs.values()) * self.layers
        initial_codes = sum(g.seed.numel() for g in self.generators.values())
        transitions = sum(
            p.numel() for g in self.generators.values() for p in g.transition.parameters()
        )
        decoder_banks = sum(
            (g.decoder_banks.numel() if hasattr(g, 'decoder_banks') else g.decoder.weight.numel())
            for g in self.generators.values()
        )
        local_mlps = sum(
            p.numel()
            for g in self.generators.values()
            if hasattr(g, 'local_mlp')
            for p in g.local_mlp.parameters()
        )
        decoder_residuals = sum(
            g.decoder_residual.numel()
            for g in self.generators.values()
            if hasattr(g, 'decoder_residual')
        )
        low_rank_adapters = sum(
            g.low_rank_u.numel() + g.low_rank_v.numel()
            for g in self.generators.values()
            if hasattr(g, 'low_rank_u')
        )
        stored_blocks = sum(p.numel() for p in self.parameters())
        return {
            'stored_blocks': stored_blocks,
            'dense_blocks': dense_blocks,
            'block_compression_ratio': dense_blocks / stored_blocks,
            'initial_codes': initial_codes,
            'transitions': transitions,
            'decoder_banks': decoder_banks,
            'local_mlps': local_mlps,
            'decoder_residuals': decoder_residuals,
            'low_rank_adapters': low_rank_adapters,
        }


class FactorizedEmbedding(nn.Module):
    """Rank-`r` tied token embedding & LM head (`E = codes @ project.weight^T`).

    Supports both full-table materialization (convenient when `B * T` is large during
    training) and two-stage zero-buffer execution (`embed_two_stage`, `logits_two_stage`)
    that never allocates the `[vocab_size, width]` table at inference.
    """

    def __init__(self, vocab_size: int, width: int, rank: int = 512):
        super().__init__()
        if not (0 < rank < width):
            raise ValueError('FactorizedEmbedding rank must satisfy 0 < rank < width')
        self.vocab_size = vocab_size
        self.width = width
        self.rank = rank
        self.codes = nn.Parameter(torch.empty(vocab_size, rank))
        self.project = nn.Linear(rank, width, bias=False)
        nn.init.normal_(self.codes, std=0.02)
        nn.init.normal_(self.project.weight, std=1.0 / math.sqrt(rank))

    @property
    def weight(self) -> torch.Tensor:
        with torch.autocast(device_type=self.codes.device.type, enabled=False):
            return self.project(self.codes)

    def embed_two_stage(self, ids: torch.Tensor) -> torch.Tensor:
        """Lookup `r`-dim token codes and project `[B, T, r] -> [B, T, width]` without building `E`."""
        return self.project(F.embedding(ids, self.codes))

    def logits_two_stage(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project `[B, T, width] -> [B, T, r] -> [B, T, vocab_size]` without building `E`."""
        # Since E = codes @ project.weight^T, hidden @ E^T = (hidden @ project.weight) @ codes^T.
        proj_w = self.project.weight.to(hidden.dtype)
        codes = self.codes.to(hidden.dtype)
        return F.linear(hidden @ proj_w, codes)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids, self.weight)


class TiledPositionEmbedding(nn.Module):
    """Learned position table generated from `values_per_row` codes via a local MLP + 8 banks."""

    def __init__(
        self,
        context: int,
        width: int,
        values_per_row: int = 256,
        *,
        tile: int = 64,
        decoder_banks: int = 8,
        local_mlp_hidden: int = 32,
    ):
        super().__init__()
        if width % tile != 0:
            raise ValueError('width must be divisible by tile')
        tiles_per_row = width // tile
        if tiles_per_row % decoder_banks != 0:
            raise ValueError('tiles_per_row must be divisible by decoder_banks')
        if values_per_row <= 0 or values_per_row >= width or values_per_row % tiles_per_row != 0:
            raise ValueError('values_per_row must divide evenly across tiles_per_row and be < width')

        self.context = context
        self.width = width
        self.tile = tile
        self.tiles_per_row = tiles_per_row
        self.d = values_per_row // tiles_per_row
        self.codes = nn.Parameter(torch.empty(context, values_per_row))
        nn.init.normal_(self.codes, std=0.02)
        self.mix = LocalTileMLP(self.d, local_mlp_hidden, depth=1)
        self.banks = nn.Parameter(torch.empty(decoder_banks, tile, self.d))
        nn.init.normal_(self.banks, std=1.0 / math.sqrt(self.d))

        idx_cpu = compute_bank_indices(context * tiles_per_row, tile, (context, width), decoder_banks)
        with torch.device('cpu'):
            order_cpu = torch.argsort(idx_cpu, stable=True)
            inv_cpu = torch.argsort(order_cpu)
        dev = self.banks.device
        self.register_buffer('order', order_cpu.to(dev), persistent=False)
        self.register_buffer('inverse', inv_cpu.to(dev), persistent=False)

    @property
    def weight(self) -> torch.Tensor:
        with torch.autocast(device_type=self.codes.device.type, enabled=False):
            z = self.mix(self.codes.reshape(-1, self.d) / 0.02)
            z = z.index_select(0, self.order).view(len(self.banks), -1, self.d)
            tiles = torch.bmm(z, self.banks.transpose(1, 2)).flatten(0, 1)
            return 0.02 * tiles.index_select(0, self.inverse).reshape(self.context, self.width)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return F.embedding(positions, self.weight)


class RMSNorm(nn.Module):
    """PyTorch 2.0+-compatible Root Mean Square Layer Normalization."""

    def __init__(self, width: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.weight, self.eps)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    normed = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    return normed.to(x.dtype) * weight.to(x.dtype)


def precompute_rope_cos_sin(
    seq_len: int,
    head_dim: int,
    *,
    base: float = 10000.0,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    if head_dim % 2 != 0:
        raise ValueError('RoPE requires an even head_dim')
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    ang = torch.cat((freqs, freqs), dim=-1)
    return ang.cos().to(dtype)[None, None, :, :], ang.sin().to(dtype)[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


def dawg_optimizer_groups(
    model: nn.Module,
    *,
    base_lr: float = 3e-4,
    generator_lr: float = 1e-2,
    low_rank_lr: float = 1e-2,
    transition_lr: float = 5e-4,
    weight_decay: float = 0.01,
    scale_matched_wd: bool = False,
) -> list[dict]:
    """Build the 4-group decoupled AdamW schedule required when training DAWG from scratch.

    Why 4 groups?
      - `seed_decoder` (`seed`, `decoder`/`decoder_banks`, `local_mlp`, `decoder_residual`)
        and `low_rank` (`low_rank_u`, `low_rank_v`) form bilinear products (`z @ D^T` and
        `U @ V^T`) whose small initial factors require ~33x larger step sizes (`1e-2` vs `3e-4`).
      - `transition` (`transition` MLP) sits inside an `L`-step residual recurrence across depth
        and uses a moderate learning rate (`5e-4`).
      - `base` (embeddings, final norm, untied LM head) uses the standard transformer LR (`3e-4`).

    When `scale_matched_wd=True`, decoupled weight decay on bilinear groups is scaled by
    `base_lr / (2 * group_lr)` (and on `transition` by `base_lr / transition_lr`) so effective
    per-step L2 shrinkage matches a dense baseline at `base_lr * weight_decay`.
    """
    seed_dec_ids: set[int] = set()
    trans_ids: set[int] = set()
    lowrank_ids: set[int] = set()

    seed_dec_params: list[nn.Parameter] = []
    trans_params: list[nn.Parameter] = []
    lowrank_params: list[nn.Parameter] = []

    for mod in model.modules():
        if isinstance(mod, TensorFamilyGenerator):
            for p in mod.transition.parameters():
                if p.requires_grad and id(p) not in trans_ids:
                    trans_ids.add(id(p))
                    trans_params.append(p)
            if hasattr(mod, 'low_rank_u'):
                for p in (mod.low_rank_u, mod.low_rank_v):
                    if p.requires_grad and id(p) not in lowrank_ids:
                        lowrank_ids.add(id(p))
                        lowrank_params.append(p)
            for p in mod.parameters():
                if (
                    p.requires_grad
                    and id(p) not in trans_ids
                    and id(p) not in lowrank_ids
                    and id(p) not in seed_dec_ids
                ):
                    seed_dec_ids.add(id(p))
                    seed_dec_params.append(p)

    claimed = seed_dec_ids | trans_ids | lowrank_ids
    base_params = [p for p in model.parameters() if p.requires_grad and id(p) not in claimed]

    def bilinear_wd(lr: float) -> float:
        return weight_decay * (base_lr / (2.0 * lr)) if (scale_matched_wd and lr > 0) else weight_decay

    def linear_wd(lr: float) -> float:
        return weight_decay * (base_lr / lr) if (scale_matched_wd and lr > 0) else weight_decay

    groups: list[dict] = []
    if base_params:
        groups.append({
            'group_name': 'base',
            'params': base_params,
            'lr': base_lr,
            'base_lr': base_lr,
            'weight_decay': weight_decay,
        })
    if seed_dec_params:
        groups.append({
            'group_name': 'seed_decoder',
            'params': seed_dec_params,
            'lr': generator_lr,
            'base_lr': generator_lr,
            'weight_decay': bilinear_wd(generator_lr),
        })
    if trans_params:
        groups.append({
            'group_name': 'transition',
            'params': trans_params,
            'lr': transition_lr,
            'base_lr': transition_lr,
            'weight_decay': linear_wd(transition_lr),
        })
    if lowrank_params:
        groups.append({
            'group_name': 'low_rank',
            'params': lowrank_params,
            'lr': low_rank_lr,
            'base_lr': low_rank_lr,
            'weight_decay': bilinear_wd(low_rank_lr),
        })
    return groups


class DAWGGPTModel(nn.Module):
    """Reference GPT-2 model with DAWG blocks and optional whole-model table compression."""

    def __init__(
        self,
        *,
        vocab_size: int = 50257,
        context: int = 1024,
        width: int = 1024,
        heads: int = 16,
        layers: int = 24,
        tile: int = 64,
        latent: int = 8,
        decoder_banks: int = 8,
        predictor_hidden: int = 256,
        transition_layers: int = 2,
        low_rank: int = 16,
        qkv_low_rank: int | None = None,
        attn_low_rank: int | None = None,
        mlp_low_rank: int | None = None,
        lora_alpha: float = 0.0,
        decoder_residual: str = 'none',
        local_mlp_hidden: int = 32,
        token_rank: int = 512,
        position_values: int = 256,
        position_mlp_hidden: int = 32,
        checkpoint_blocks: bool = True,
    ):
        super().__init__()
        if width % heads != 0:
            raise ValueError('width must be divisible by heads')
        self.vocab_size = vocab_size
        self.context = context
        self.width = width
        self.heads = heads
        self.layers = layers
        self.checkpoint_blocks = checkpoint_blocks

        if token_rank > 0:
            self.tokens: nn.Module = FactorizedEmbedding(vocab_size, width, token_rank)
        else:
            emb = nn.Embedding(vocab_size, width)
            nn.init.normal_(emb.weight, std=0.02)
            self.tokens = emb

        if position_values > 0:
            self.positions: nn.Module = TiledPositionEmbedding(
                context,
                width,
                position_values,
                tile=tile,
                decoder_banks=decoder_banks,
                local_mlp_hidden=position_mlp_hidden,
            )
        else:
            pos = nn.Embedding(context, width)
            nn.init.normal_(pos.weight, std=0.02)
            self.positions = pos

        self.final_norm = nn.LayerNorm(width, eps=1e-5)
        specs = gpt_block_specs(
            width,
            layers,
            low_rank=low_rank,
            qkv_low_rank=qkv_low_rank,
            attn_low_rank=attn_low_rank,
            mlp_low_rank=mlp_low_rank,
            decoder_residual=decoder_residual,
        )
        self.stack = DAWGStackGenerator(
            specs,
            layers=layers,
            tile=tile,
            latent=latent,
            decoder_banks=decoder_banks,
            predictor_hidden=predictor_hidden,
            transition_layers=transition_layers,
            depth_key=True,
            local_mlp_hidden=local_mlp_hidden,
            lora_alpha=lora_alpha,
        )

    def _gpt_block(self, x: torch.Tensor, p: dict[str, torch.Tensor], _layer: int) -> torch.Tensor:
        b, t, d = x.shape
        n = F.layer_norm(x, (d,), p['ln1_w'].to(x.dtype), p['ln1_b'].to(x.dtype), 1e-5)
        q, k, v = F.linear(n, p['qkv_w'].to(x.dtype), p['qkv_b'].to(x.dtype)).split(d, dim=-1)
        hd = d // self.heads
        q, k, v = (a.reshape(b, t, self.heads, hd).transpose(1, 2) for a in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().reshape(b, t, d)
        x = x + F.linear(a, p['attn_w'].to(x.dtype), p['attn_b'].to(x.dtype))
        n = F.layer_norm(x, (d,), p['ln2_w'].to(x.dtype), p['ln2_b'].to(x.dtype), 1e-5)
        h = F.gelu(F.linear(n, p['up_w'].to(x.dtype), p['up_b'].to(x.dtype)), approximate='tanh')
        return x + F.linear(h, p['down_w'].to(x.dtype), p['down_b'].to(x.dtype))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.ndim != 2 or ids.shape[1] > self.context:
            raise ValueError('Expected [batch, seq_len] token IDs within context')
        table = self.tokens.weight
        pos = torch.arange(ids.shape[1], device=ids.device)
        x = F.embedding(ids, table) + self.positions(pos)
        x = self.stack.forward_blocks(x, self._gpt_block, checkpoint_blocks=self.checkpoint_blocks)
        return F.linear(self.final_norm(x), table.to(x.dtype))

    @torch.no_grad()
    def forward_cached(
        self,
        ids: torch.Tensor,
        cache: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Zero-materialization inference: bank-projected latent GEMM/GEMV, factored LoRA, 2-stage tokens."""
        if cache is None:
            cache = self.stack.prepare_latent_cache()
        b, t = ids.shape
        d = self.width
        hd = d // self.heads
        pos = torch.arange(t, device=ids.device)
        if isinstance(self.tokens, FactorizedEmbedding):
            x = self.tokens.embed_two_stage(ids) + self.positions(pos)
        else:
            x = self.tokens(ids) + self.positions(pos)

        for layer in range(self.layers):
            ln1_w = self.stack.vector_from_cache('ln1_w', layer, cache)
            ln1_b = self.stack.vector_from_cache('ln1_b', layer, cache)
            n = F.layer_norm(x, (d,), ln1_w.to(x.dtype), ln1_b.to(x.dtype), 1e-5)

            qkv_b = self.stack.vector_from_cache('qkv_b', layer, cache)
            qkv = self.stack.linear_from_refined(n, 'qkv_w', layer, cache, qkv_b)
            q, k, v = qkv.split(d, dim=-1)
            q, k, v = (a.reshape(b, t, self.heads, hd).transpose(1, 2) for a in (q, k, v))
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            a = a.transpose(1, 2).contiguous().reshape(b, t, d)

            attn_b = self.stack.vector_from_cache('attn_b', layer, cache)
            x = x + self.stack.linear_from_refined(a, 'attn_w', layer, cache, attn_b)

            ln2_w = self.stack.vector_from_cache('ln2_w', layer, cache)
            ln2_b = self.stack.vector_from_cache('ln2_b', layer, cache)
            n = F.layer_norm(x, (d,), ln2_w.to(x.dtype), ln2_b.to(x.dtype), 1e-5)

            up_b = self.stack.vector_from_cache('up_b', layer, cache)
            up = F.gelu(
                self.stack.linear_from_refined(n, 'up_w', layer, cache, up_b),
                approximate='tanh',
            )
            down_b = self.stack.vector_from_cache('down_b', layer, cache)
            x = x + self.stack.linear_from_refined(up, 'down_w', layer, cache, down_b)

        x = self.final_norm(x)
        if isinstance(self.tokens, FactorizedEmbedding):
            return self.tokens.logits_two_stage(x)
        return F.linear(x, self.tokens.weight.to(x.dtype))


class DAWGLlamaModel(nn.Module):
    """Reference modern transformer (`RMSNorm + RoPE + GQA + SwiGLU`) with DAWG layers."""

    def __init__(
        self,
        *,
        vocab_size: int = 32000,
        context: int = 2048,
        width: int = 1024,
        heads: int = 16,
        kv_heads: int = 4,
        intermediate_size: int | None = None,
        layers: int = 24,
        tile: int = 64,
        latent: int = 8,
        decoder_banks: int = 8,
        predictor_hidden: int = 256,
        transition_layers: int = 2,
        low_rank: int = 16,
        local_mlp_hidden: int = 32,
        token_rank: int = 512,
        tie_embeddings: bool = True,
        rope_base: float = 10000.0,
        norm_eps: float = 1e-6,
        checkpoint_blocks: bool = True,
    ):
        super().__init__()
        if width % heads != 0:
            raise ValueError('width must be divisible by heads')
        if heads % kv_heads != 0:
            raise ValueError('heads must be divisible by kv_heads')
        self.vocab_size = vocab_size
        self.context = context
        self.width = width
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = width // heads
        self.kv_groups = heads // kv_heads
        self.layers = layers
        self.rope_base = rope_base
        self.norm_eps = norm_eps
        self.tie_embeddings = tie_embeddings
        self.checkpoint_blocks = checkpoint_blocks

        if token_rank > 0:
            self.tokens: nn.Module = FactorizedEmbedding(vocab_size, width, token_rank)
        else:
            emb = nn.Embedding(vocab_size, width)
            nn.init.normal_(emb.weight, std=0.02)
            self.tokens = emb

        if not tie_embeddings:
            self.lm_head = nn.Linear(width, vocab_size, bias=False)
            nn.init.normal_(self.lm_head.weight, std=0.02)

        self.final_norm = RMSNorm(width, eps=norm_eps)
        specs = llama_block_specs(
            width,
            layers,
            heads=heads,
            kv_heads=kv_heads,
            intermediate_size=intermediate_size,
            head_dim=self.head_dim,
            low_rank=low_rank,
        )
        self.stack = DAWGStackGenerator(
            specs,
            layers=layers,
            tile=tile,
            latent=latent,
            decoder_banks=decoder_banks,
            predictor_hidden=predictor_hidden,
            transition_layers=transition_layers,
            depth_key=True,
            local_mlp_hidden=local_mlp_hidden,
        )

    def _attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        b, t, _ = q.shape
        q = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = precompute_rope_cos_sin(
            t, self.head_dim, base=self.rope_base, device=q.device, dtype=q.dtype
        )
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.kv_groups > 1:
            k = k.repeat_interleave(self.kv_groups, dim=1)
            v = v.repeat_interleave(self.kv_groups, dim=1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return a.transpose(1, 2).contiguous().view(b, t, self.heads * self.head_dim)

    def _llama_block(self, x: torch.Tensor, p: dict[str, torch.Tensor], _layer: int) -> torch.Tensor:
        n = rms_norm(x, p['attn_norm'], self.norm_eps)
        q = F.linear(n, p['q_proj'].to(x.dtype))
        k = F.linear(n, p['k_proj'].to(x.dtype))
        v = F.linear(n, p['v_proj'].to(x.dtype))
        x = x + F.linear(self._attend(q, k, v), p['o_proj'].to(x.dtype))

        n = rms_norm(x, p['ffn_norm'], self.norm_eps)
        gate = F.silu(F.linear(n, p['gate_proj'].to(x.dtype)))
        up = F.linear(n, p['up_proj'].to(x.dtype))
        return x + F.linear(gate * up, p['down_proj'].to(x.dtype))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.ndim != 2 or ids.shape[1] > self.context:
            raise ValueError('Expected [batch, seq_len] token IDs within context')
        if self.tie_embeddings:
            table = self.tokens.weight
            x = F.embedding(ids, table)
            x = self.stack.forward_blocks(x, self._llama_block, checkpoint_blocks=self.checkpoint_blocks)
            return F.linear(self.final_norm(x), table.to(x.dtype))
        x = (
            self.tokens.embed_two_stage(ids)
            if isinstance(self.tokens, FactorizedEmbedding)
            else self.tokens(ids)
        )
        x = self.stack.forward_blocks(x, self._llama_block, checkpoint_blocks=self.checkpoint_blocks)
        return self.lm_head(self.final_norm(x))

    @torch.no_grad()
    def forward_cached(
        self,
        ids: torch.Tensor,
        cache: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Zero-materialization inference for GQA/RoPE/SwiGLU using bank-projected latent GEMV/GEMM."""
        if cache is None:
            cache = self.stack.prepare_latent_cache()
        x = (
            self.tokens.embed_two_stage(ids)
            if isinstance(self.tokens, FactorizedEmbedding)
            else self.tokens(ids)
        )
        for layer in range(self.layers):
            attn_norm = self.stack.vector_from_cache('attn_norm', layer, cache)
            n = rms_norm(x, attn_norm, self.norm_eps)
            q = self.stack.linear_from_refined(n, 'q_proj', layer, cache)
            k = self.stack.linear_from_refined(n, 'k_proj', layer, cache)
            v = self.stack.linear_from_refined(n, 'v_proj', layer, cache)
            x = x + self.stack.linear_from_refined(self._attend(q, k, v), 'o_proj', layer, cache)

            ffn_norm = self.stack.vector_from_cache('ffn_norm', layer, cache)
            n = rms_norm(x, ffn_norm, self.norm_eps)
            gate = F.silu(self.stack.linear_from_refined(n, 'gate_proj', layer, cache))
            up = self.stack.linear_from_refined(n, 'up_proj', layer, cache)
            x = x + self.stack.linear_from_refined(gate * up, 'down_proj', layer, cache)

        x = self.final_norm(x)
        if not self.tie_embeddings:
            return self.lm_head(x)
        if isinstance(self.tokens, FactorizedEmbedding):
            return self.tokens.logits_two_stage(x)
        return F.linear(x, self.tokens.weight.to(x.dtype))


def _self_test() -> dict:
    """Verify exact paper parameter counts, cached-inference equivalence, and GQA training."""
    torch.manual_seed(0)

    # 1. Parameter accounting on the paper's flagship 24-layer, width-1024 configurations
    #    (instantiated on 'meta' device so verification uses zero RAM and runs instantaneously).
    with torch.device('meta'):
        combined = DAWGGPTModel(
            vocab_size=50257,
            context=1024,
            width=1024,
            heads=16,
            layers=24,
            tile=64,
            latent=8,
            decoder_banks=8,
            predictor_hidden=256,
            transition_layers=2,
            low_rank=16,
            local_mlp_hidden=32,
            token_rank=512,
            position_values=256,
        )
        combined_breakdown = combined.stack.parameter_breakdown()
        combined_total = sum(p.numel() for p in combined.parameters())
        token_params = sum(p.numel() for p in combined.tokens.parameters())
        pos_params = sum(p.numel() for p in combined.positions.parameters())

        main_model = DAWGGPTModel(
            vocab_size=50257,
            context=1024,
            width=1024,
            heads=16,
            layers=24,
            tile=64,
            latent=16,
            decoder_banks=8,
            predictor_hidden=256,
            transition_layers=2,
            qkv_low_rank=32,
            attn_low_rank=32,
            mlp_low_rank=30,
            lora_alpha=16.0,
            decoder_residual='mlp',
            local_mlp_hidden=0,
            token_rank=0,
            position_values=0,
        )
        main_breakdown = main_model.stack.parameter_breakdown()
        main_total = sum(p.numel() for p in main_model.parameters())

    assert combined_breakdown['stored_blocks'] == 7_943_904, combined_breakdown
    assert combined_breakdown['dense_blocks'] == 302_309_376, combined_breakdown
    assert token_params == 26_255_872, token_params
    assert pos_params == 271_360, pos_params
    assert combined_total == 34_473_184, combined_total

    assert main_breakdown['stored_blocks'] == 15_779_264, main_breakdown
    assert main_total == 68_293_056, main_total

    # 2. Numerical equivalence between materialized forward and Section 10 cached inference
    #    (with non-zero learned V factors so factored LoRA `(x @ V) @ U^T` is actively tested).
    gpt_small = DAWGGPTModel(
        vocab_size=256,
        context=32,
        width=128,
        heads=4,
        layers=4,
        tile=64,
        latent=8,
        decoder_banks=2,
        predictor_hidden=64,
        low_rank=8,
        local_mlp_hidden=16,
        token_rank=64,
        position_values=64,
    ).eval()
    with torch.no_grad():
        for g in gpt_small.stack.generators.values():
            if hasattr(g, 'low_rank_v'):
                g.low_rank_v.normal_(std=0.05)
    ids = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        logits_train_path = gpt_small(ids)
        logits_cached_path = gpt_small.forward_cached(ids)
        raw_cache = gpt_small.stack.precompute_refined_codes()
        logits_raw_cache = gpt_small.forward_cached(ids, raw_cache)
    max_diff_gpt = float((logits_train_path - logits_cached_path).abs().max())
    torch.testing.assert_close(logits_train_path, logits_cached_path, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(logits_train_path, logits_raw_cache, atol=1e-5, rtol=1e-4)

    # Verify single-bank and 8-bank + decoder_residual bank-projected latent GEMV paths.
    for banks, res in ((1, 'none'), (8, 'mlp')):
        g_test = DAWGGPTModel(
            vocab_size=256,
            context=32,
            width=128,
            heads=4,
            layers=2,
            tile=64,
            latent=8,
            decoder_banks=banks,
            predictor_hidden=32,
            low_rank=4,
            decoder_residual=res,
            local_mlp_hidden=16,
            token_rank=64,
            position_values=0,
        ).eval()
        with torch.no_grad():
            for g in g_test.stack.generators.values():
                if hasattr(g, 'decoder_residual'):
                    g.decoder_residual.normal_(std=0.05)
            torch.testing.assert_close(g_test(ids), g_test.forward_cached(ids), atol=1e-5, rtol=1e-4)

    # 3. Modern transformer (RMSNorm + RoPE + GQA + SwiGLU) checkpointed training + cached inference.
    llama_small = DAWGLlamaModel(
        vocab_size=256,
        context=32,
        width=128,
        heads=8,
        kv_heads=2,
        intermediate_size=256,
        layers=4,
        tile=64,
        latent=8,
        decoder_banks=2,
        predictor_hidden=64,
        low_rank=8,
        local_mlp_hidden=16,
        token_rank=64,
        checkpoint_blocks=True,
    )
    opt_groups = dawg_optimizer_groups(llama_small, scale_matched_wd=True)
    assert [g['group_name'] for g in opt_groups] == [
        'base', 'seed_decoder', 'transition', 'low_rank'
    ]
    optimizer = torch.optim.AdamW(opt_groups)

    x_ids = ids[:, :-1]
    y_ids = ids[:, 1:]
    llama_small.train()
    loss_before = F.cross_entropy(llama_small(x_ids).reshape(-1, 256), y_ids.reshape(-1))
    loss_before.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    llama_small.eval()
    with torch.no_grad():
        loss_after = F.cross_entropy(llama_small(x_ids).reshape(-1, 256), y_ids.reshape(-1))
        logits_llama_full = llama_small(x_ids)
        logits_llama_cached = llama_small.forward_cached(x_ids)
    assert float(loss_after) < float(loss_before), (float(loss_before), float(loss_after))
    max_diff_llama = float((logits_llama_full - logits_llama_cached).abs().max())
    torch.testing.assert_close(logits_llama_full, logits_llama_cached, atol=1e-5, rtol=1e-4)

    return {
        'status': 'ok',
        'paper_34_47M_combined': {
            'total_params': combined_total,
            'stored_blocks': combined_breakdown['stored_blocks'],
            'token_params': token_params,
            'position_params': pos_params,
            'whole_model_ratio': round(354_823_168 / combined_total, 4),
        },
        'paper_68_29M_main_tuned': {
            'total_params': main_total,
            'stored_blocks': main_breakdown['stored_blocks'],
            'block_ratio': round(float(main_breakdown['block_compression_ratio']), 4),
        },
        'cached_inference_max_logit_diff_gpt': max_diff_gpt,
        'cached_inference_max_logit_diff_llama_gqa': max_diff_llama,
        'llama_gqa_step_loss': {
            'before': round(float(loss_before), 4),
            'after': round(float(loss_after), 4),
        },
    }


if __name__ == '__main__':
    print(json.dumps(_self_test(), indent=2))
