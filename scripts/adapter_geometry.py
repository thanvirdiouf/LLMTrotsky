"""Compare delivered LoRA updates without loading base weights or making dense deltas."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from safetensors.numpy import load

from train_ghost_adapter import BASE, REV

ROOT = Path(__file__).resolve().parents[1]
PACKS = ('ghost-expanded', 'ghost-targeted', 'ghost-sustained', 'lora-1e-4', 'lora-1e-5')


def read_adapter(path):
    with ZipFile(path) as archive:
        cfg = json.loads(archive.read('adapter_config.json'))
        raw = archive.read('adapter_model.safetensors')
    if ((cfg['base_model_name_or_path'], cfg['revision']) != (BASE, REV)
            or cfg['peft_type'] != 'LORA' or cfg['bias'] != 'none'
            or any(cfg.get(k) for k in ('use_rslora', 'use_dora', 'fan_in_fan_out',
                                        'rank_pattern', 'alpha_pattern', 'lora_bias'))):
        raise ValueError(f'Incompatible adapter: {path}')
    tensors = load(raw)
    pairs = {}
    for key, a in tensors.items():
        if not key.endswith('.lora_A.weight'):
            continue
        b = tensors[key.replace('.lora_A.', '.lora_B.')]
        name = key.removesuffix('.lora_A.weight')
        if (a.ndim != 2 or b.ndim != 2 or a.shape[0] != cfg['r'] or b.shape[1] != cfg['r']
                or not np.isfinite(a).all() or not np.isfinite(b).all()):
            raise ValueError(f'Bad factors: {name}')
        pairs[name] = (a, b, cfg['lora_alpha'] / cfg['r'])
    if len(pairs) != 248 or len(tensors) != 2 * len(pairs):
        raise ValueError('Expected 248 paired projections')
    return hashlib.sha256(raw).hexdigest(), pairs


def inner(left, right):
    """Frobenius inner product of two scaled BA updates via rank-sized products."""
    a, b, scale = left
    c, d, other = right
    if (a.shape[1], b.shape[0]) != (c.shape[1], d.shape[0]):
        raise ValueError('Projection shapes differ')
    return float(scale * other * np.sum((b.astype(float).T @ d) * (a.astype(float) @ c.T)))


def compare(reference, candidate):
    if reference.keys() != candidate.keys():
        raise ValueError('Mismatched projection sets')
    groups = defaultdict(lambda: np.zeros(4))
    for name, ref in reference.items():
        cur = candidate[name]
        layer, block, proj = name.split('.layers.')[1].split('.')
        values = (ref[0].shape[1] * ref[1].shape[0], inner(ref, ref),
                  inner(cur, cur), inner(ref, cur))
        for group in ('all', 'layer.' + layer, block, block + '.' + proj, name):
            groups[group] += values
    result = {}
    for group, (count, rr, cc, rc) in groups.items():
        result[group] = dict(entries=int(count), norm=math.sqrt(cc), rms=math.sqrt(cc/count),
                             cosine=rc/math.sqrt(rr*cc) if rr*cc else None,
                             distance=math.sqrt(max(0., rr+cc-2*rc)),
                             energy_share=cc/groups['all'][2] if groups['all'][2] else None)
    return result


def analyze():
    def read(tag):
        return read_adapter(ROOT/'delivery'/f'trotsky-qwen3.5-9b-{tag}.zip')
    sha, ref = read(PACKS[0])
    result = {}
    for tag in PACKS:
        digest, cur = (sha, ref) if tag == PACKS[0] else read(tag)
        result[tag] = dict(weights_sha256=digest, groups=compare(ref, cur))
    return result


if __name__ == '__main__':
    print(json.dumps(analyze(), sort_keys=True, allow_nan=False))
