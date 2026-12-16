"""GPU / AMD Radeon (ROCm/HIP) device resolution, precision policy, and diagnostics."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F

GPU_ALIASES = ('cuda', 'rocm', 'hip', 'radeon', 'gpu')
DEFAULT_ROCM_INDEX_URL = 'https://download.pytorch.org/whl/rocm7.2'
DTYPE_MAP = {
    'bf16': torch.bfloat16,
    'fp16': torch.float16,
    'fp32': torch.float32,
}


def is_rocm() -> bool:
    """Return True when PyTorch was built with AMD ROCm/HIP."""
    return bool(getattr(torch.version, 'hip', None))


def backend_name(device: torch.device | str) -> str:
    dev = torch.device(device)
    if dev.type == 'cuda':
        return 'rocm' if is_rocm() else 'cuda'
    return dev.type


def _decode_kfd_gfx(target_version: int) -> str | None:
    if target_version <= 0:
        return None
    major = target_version // 10000
    minor = (target_version // 100) % 100
    stepping = target_version % 100
    return f'gfx{major}{minor:x}{stepping:x}'


def detect_kfd_gpus() -> list[dict]:
    """Inspect Linux AMD KFD sysfs topology to discover installed Radeon/Instinct GPUs."""
    root = Path('/sys/class/kfd/kfd/topology/nodes')
    if not root.is_dir():
        return []
    found = []
    for node_dir in sorted(root.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 9999):
        props_file = node_dir / 'properties'
        if not props_file.is_file():
            continue
        props = {}
        try:
            for line in props_file.read_text().splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1].lstrip('-').isdigit():
                    props[parts[0]] = int(parts[1])
        except OSError:
            continue
        simd_count = props.get('simd_count', 0)
        gfx = _decode_kfd_gfx(props.get('gfx_target_version', 0))
        if simd_count > 0 and gfx:
            found.append({
                'kfd_node': node_dir.name,
                'gfx_arch': gfx,
                'simd_count': simd_count,
                'device_id': hex(props['device_id']) if 'device_id' in props else None,
            })
    return found


def kfd_access_status() -> dict:
    kfd = Path('/dev/kfd')
    exists = kfd.exists()
    return {
        'kfd_exists': exists,
        'kfd_accessible': bool(exists and os.access(kfd, os.R_OK | os.W_OK)),
    }


def _normalize_device_string(spec: str) -> str:
    raw = spec.strip().lower()
    if raw in ('', 'auto'):
        return 'auto'
    prefix, sep, rest = raw.partition(':')
    if prefix in GPU_ALIASES:
        if sep:
            if not rest.isdigit():
                raise ValueError(f'Invalid device index in {spec!r}')
            return f'cuda:{rest}'
        return 'cuda'
    return raw


def gpu_unavailable_message(requested: str | torch.device) -> str:
    lines = [f'Requested GPU device {str(requested)!r}, but no PyTorch GPU is currently available.']
    kfd_gpus = detect_kfd_gpus()
    access = kfd_access_status()
    if kfd_gpus and not is_rocm():
        arches = ', '.join(g['gfx_arch'] for g in kfd_gpus)
        lines.append(
            f'Detected AMD GPU(s) ({arches}), but PyTorch {torch.__version__} is not a ROCm build '
            f'(torch.version.hip={torch.version.hip!r}, torch.version.cuda={torch.version.cuda!r}).'
        )
        lines.append(
            f'Install ROCm PyTorch: pip install --upgrade --force-reinstall torch --index-url {DEFAULT_ROCM_INDEX_URL}'
        )
    if access['kfd_exists'] and not access['kfd_accessible']:
        lines.append(
            '/dev/kfd exists but is not readable/writable by the current user. '
            'Add your user to the render and video groups and start a new login session:'
        )
        lines.append('  sudo usermod -aG render,video "$USER"')
    if len(kfd_gpus) > 1:
        lines.append(
            'Multiple AMD GPUs detected (e.g. discrete Radeon + integrated GPU). '
            'Select the discrete card with HIP_VISIBLE_DEVICES=0 (or ROCR_VISIBLE_DEVICES=0).'
        )
    lines.append('Run `python -m weightlab.device` for full diagnostics, or pass `--device cpu`.')
    return '\n'.join(lines)


def resolve_device(spec: str | torch.device | None = 'auto') -> torch.device:
    """Resolve 'auto', 'cuda', 'rocm', 'hip', 'radeon', 'gpu', 'cpu' (with optional :index)."""
    if isinstance(spec, torch.device):
        dev = spec
    else:
        norm = _normalize_device_string('auto' if spec is None else str(spec))
        if norm == 'auto':
            return torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        dev = torch.device(norm)
    if dev.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError(gpu_unavailable_message(spec))
    return dev


def gcn_arch(device: torch.device | str) -> str | None:
    dev = torch.device(device)
    if dev.type != 'cuda' or not is_rocm() or not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(dev)
    name = getattr(props, 'gcnArchName', None)
    if not name:
        return None
    return str(name).split(':', 1)[0].strip().lower()


def arch_has_native_bf16(arch: str | None) -> bool | None:
    """Return whether an AMD GCN/CDNA/RDNA architecture has native hardware BF16 support."""
    if not arch:
        return None
    base = arch.split(':', 1)[0].strip().lower()
    if base.startswith(('gfx11', 'gfx12', 'gfx94', 'gfx95')) or base in ('gfx908', 'gfx90a'):
        return True
    if base.startswith(('gfx8', 'gfx10')) or base in ('gfx900', 'gfx902', 'gfx906', 'gfx909', 'gfx90c'):
        return False
    return None


def has_native_bf16(device: torch.device | str) -> bool:
    """Return True if the target device supports native hardware BF16 compute."""
    dev = torch.device(device)
    if dev.type == 'cpu':
        return True
    if dev.type != 'cuda' or not torch.cuda.is_available():
        return False
    if is_rocm():
        native = arch_has_native_bf16(gcn_arch(dev))
        if native is not None:
            return native
    return bool(torch.cuda.is_bf16_supported())


def resolve_amp_mode(device: torch.device | str, requested: str = 'auto') -> str:
    """Resolve AMP mode ('auto', 'fp32', 'bf16', 'fp16') for a device.

    On AMD RDNA2 (e.g. gfx1030 RX 6800/6900 XT), native BF16 hardware is absent so
    'auto' selects 'fp16' (with GradScaler) instead of slow/emulated BF16.
    """
    dev = torch.device(device)
    mode = requested.strip().lower()
    if mode not in ('auto', 'fp32', 'bf16', 'fp16'):
        raise ValueError(f'Unknown AMP mode: {requested!r}')
    if mode != 'auto':
        return mode
    if dev.type != 'cuda':
        return 'fp32'
    return 'bf16' if has_native_bf16(dev) else 'fp16'


def resolve_model_dtype(device: torch.device | str, requested: str = 'auto') -> torch.dtype:
    """Resolve model evaluation/generation dtype ('auto', 'bf16', 'fp16', 'fp32').

    Transformer activations can overflow FP16, while RDNA2 lacks native BF16 hardware.
    'auto' therefore selects BF16 on native-BF16 GPUs/CPU and FP32 on GPUs without
    native BF16 (such as RDNA2 gfx1030).
    """
    dev = torch.device(device)
    mode = requested.strip().lower()
    if mode in DTYPE_MAP:
        return DTYPE_MAP[mode]
    if mode != 'auto':
        raise ValueError(f'Unknown dtype: {requested!r}')
    if dev.type == 'cuda' and not has_native_bf16(dev):
        return torch.float32
    return torch.bfloat16


def configure_fp32_precision() -> None:
    """Ensure exact FP32 matrix math (no TF32 truncation) across CUDA and ROCm."""
    torch.set_float32_matmul_precision('highest')
    cuda_backend = getattr(torch.backends, 'cuda', None)
    matmul = getattr(cuda_backend, 'matmul', None)
    if matmul is not None and hasattr(matmul, 'allow_tf32'):
        matmul.allow_tf32 = False


def synchronize(device: torch.device | str) -> None:
    dev = torch.device(device)
    if dev.type == 'cuda' and torch.cuda.is_available():
        torch.cuda.synchronize(dev)


def reset_peak_memory_stats(device: torch.device | str) -> None:
    dev = torch.device(device)
    if dev.type == 'cuda' and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)


def max_memory_allocated(device: torch.device | str) -> int | None:
    dev = torch.device(device)
    if dev.type == 'cuda' and torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated(dev))
    return None


def empty_cache(device: torch.device | str) -> None:
    dev = torch.device(device)
    if dev.type == 'cuda' and torch.cuda.is_available():
        torch.cuda.empty_cache()


def manual_seed_all(seed: int, device: torch.device | str) -> None:
    torch.manual_seed(seed)
    dev = torch.device(device)
    if dev.type == 'cuda' and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_info(device: torch.device | str) -> dict:
    dev = torch.device(device)
    info = {
        'device': str(dev),
        'backend': backend_name(dev),
        'torch_version': torch.__version__,
        'hip_version': getattr(torch.version, 'hip', None),
        'cuda_version': getattr(torch.version, 'cuda', None),
        'name': None,
        'gcn_arch': None,
        'total_memory_bytes': None,
        'native_bf16': has_native_bf16(dev),
        'recommended_amp': resolve_amp_mode(dev, 'auto'),
        'recommended_model_dtype': str(resolve_model_dtype(dev, 'auto')).replace('torch.', ''),
    }
    if dev.type == 'cuda' and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(dev)
        info['name'] = props.name
        info['gcn_arch'] = gcn_arch(dev)
        info['total_memory_bytes'] = int(props.total_memory)
    return info


def diagnostics() -> dict:
    available = torch.cuda.is_available()
    arch_list = []
    if hasattr(torch.cuda, 'get_arch_list'):
        try:
            arch_list = list(torch.cuda.get_arch_list())
        except Exception:
            arch_list = []
    devices = []
    if available:
        for i in range(torch.cuda.device_count()):
            devices.append(device_info(torch.device(f'cuda:{i}')))
    report = {
        'torch_version': torch.__version__,
        'is_rocm_build': is_rocm(),
        'hip_version': getattr(torch.version, 'hip', None),
        'cuda_version': getattr(torch.version, 'cuda', None),
        'gpu_available': available,
        'device_count': len(devices),
        'compiled_arch_list': arch_list,
        'devices': devices,
        'kfd': kfd_access_status(),
        'kfd_gpus': detect_kfd_gpus(),
        'env': {
            k: os.environ.get(k)
            for k in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES', 'HSA_OVERRIDE_GFX_VERSION')
            if os.environ.get(k) is not None
        },
    }
    if not available:
        report['hint'] = gpu_unavailable_message('rocm')
    return report


def run_smoke_test(device: torch.device) -> dict:
    amp_mode = resolve_amp_mode(device, 'auto')
    amp_dtype = torch.bfloat16 if amp_mode == 'bf16' else (torch.float16 if amp_mode == 'fp16' else torch.float32)
    amp_enabled = amp_mode in ('bf16', 'fp16')
    x = torch.randn(2, 4, 16, 32, device=device, requires_grad=True)
    w = torch.randn(32, 32, device=device, requires_grad=True)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
        q = x @ w
        y = F.scaled_dot_product_attention(q, q, q, is_causal=True)
        loss = y.square().mean()
    loss.backward()
    synchronize(device)
    assert torch.isfinite(loss).item() and torch.isfinite(x.grad).all().item() and torch.isfinite(w.grad).all().item()
    return {
        'ok': True,
        'device': str(device),
        'backend': backend_name(device),
        'amp_mode': amp_mode,
        'loss': float(loss.detach()),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='auto', help='Device to test with --smoke (auto, rocm, cuda, cpu).')
    p.add_argument('--smoke', action='store_true', help='Run a quick matmul + SDPA + autocast smoke check.')
    a = p.parse_args()
    out = diagnostics()
    if a.smoke:
        dev = resolve_device(a.device)
        out['smoke'] = run_smoke_test(dev)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
