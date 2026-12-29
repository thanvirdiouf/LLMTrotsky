"""Reproducible fresh rank-eight LoRA for the paired dialogue comparison."""
import hashlib
import math


def initial_factors(shapes):
    """Draw A uniformly within 1/sqrt(fan_in). Zero B gives zero initial update."""
    import numpy as np

    suffix = '.lora_A.weight'
    layers = sorted(name[:-len(suffix)] for name in shapes if name.endswith(suffix))
    if not layers or len(shapes) != 2 * len(layers):
        raise ValueError('Expected pairs of LoRA matrices only')
    rng = np.random.RandomState(42)
    for layer in layers:
        a, b = layer + suffix, layer + '.lora_B.weight'
        x, y = shapes[a], shapes.get(b, ())
        if len(x) != 2 or len(y) != 2 or x[0] != 8 or y[1] != 8 or min(x[1], y[0]) <= 0:
            raise ValueError(f'Unexpected LoRA geometry for {layer}')
        bound = 1 / math.sqrt(x[1])
        yield a, rng.uniform(-bound, bound, x).astype('<f4')
        yield b, np.zeros(y, dtype='<f4')


def fingerprint(factors):
    h = hashlib.sha256()
    for name in sorted(factors):
        arr = factors[name]
        h.update(f'{name} {arr.shape} {arr.dtype}\n'.encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def reset_adapter(model, expected):
    """Replace all trainable factors before optimizer construction, then read back."""
    import torch

    params = {k.replace('.default.weight', '.weight'): v
              for k, v in model.named_parameters() if v.requires_grad}
    if len(params) != 496 or any(p.dtype != torch.float32 or str(p.device) != 'cuda:0'
                                 for p in params.values()):
        raise ValueError('Expected 496 FP32 adapter tensors on GPU 0')
    shapes = {k: tuple(p.shape) for k, p in params.items()}
    with torch.no_grad():
        for name, value in initial_factors(shapes):
            params[name].copy_(torch.from_numpy(value))
    actual = fingerprint({k: p.detach().cpu().numpy() for k, p in params.items()})
    if actual != expected:
        raise ValueError('Fresh adapter differs from frozen initialization')
    return actual
