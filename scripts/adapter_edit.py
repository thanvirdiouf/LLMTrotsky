"""Reversible, inference-only edits of ordinary PEFT LoRA B tensors."""
from contextlib import contextmanager
import hashlib
import re


def signature(named_tensors):
    digest = hashlib.sha256()
    for name, tensor in sorted(named_tensors.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def edited_weights(model, factors):
    """Use a copy of each B for restoration, even if generation fails."""
    import torch
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Only frozen inference models are supported')
    tensors = {}
    for name, layer in model.named_modules():
        if not hasattr(layer, 'lora_B') or 'default' not in layer.lora_B:
            continue
        match = re.search(r'\.layers\.(\d+)\.', name)
        if (not match or layer.active_adapters != ['default'] or layer.merged
                or layer.disable_adapters or layer.scaling != {'default': 2.0}
                or layer.r['default'] != 8 or layer.lora_alpha['default'] != 16):
            raise ValueError(f'Unexpected adapter on {name}')
        tensors[name] = layer.lora_B['default'].weight
    if set(tensors) != set(factors) or len(tensors) != 248:
        raise ValueError('Incomplete or unexpected projection set')
    if not all(0 < value <= 1 for value in factors.values()):
        raise ValueError('Expected attenuation only')
    with torch.no_grad():
        before = signature(tensors)
        originals = {n: t.clone() for n, t in tensors.items()}
        receipt = dict(before=before, count=len(tensors))
        try:
            for name, t in tensors.items():
                t.mul_(factors[name])
                if not torch.equal(t, originals[name] * factors[name]):
                    raise ValueError(f'Edit failed on {name}')
            receipt['edited'] = signature(tensors)
            yield receipt
            if signature(tensors) != receipt['edited']:
                raise ValueError('Adapter changed during generation')
        finally:
            for name, t in tensors.items():
                t.copy_(originals[name])
            receipt['restored'] = signature(tensors)
            if receipt['restored'] != before:
                raise ValueError('Restoration failed')
