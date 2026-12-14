"""Reduce the leading singular component of each BA while matching half-strength norm."""
from contextlib import contextmanager

import numpy as np


def transform(a, b):
    """Return an r x r right multiplier for B and original leading energy share."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
        raise ValueError('Incompatible LoRA factors')
    rb = np.linalg.qr(b.astype(float), mode='r')
    ra = np.linalg.qr(a.T.astype(float), mode='r')
    if rb.shape[0] != rb.shape[1] or np.linalg.matrix_rank(rb) < rb.shape[0]:
        raise ValueError('B must have full column rank')
    # The small core has the same nonzero singular values as BA.
    u, s, _ = np.linalg.svd(rb @ ra.T)
    if len(s) < 2 or np.isclose(s[0], s[1], atol=0):
        raise ValueError('No unique leading direction')
    share = s[0]**2 / (s @ s)
    # Halving one singular value removes 3/4 of its squared energy.
    gain = 0.5 / np.sqrt(1 - 0.75 * share)
    reduced = rb - 0.5 * np.outer(u[:, 0], u[:, 0] @ rb)
    return gain * np.linalg.solve(rb, reduced), float(share)


def apply(b, matrix):
    """Fixed summation order makes the edited float32 bytes reproducible."""
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (b.shape[1], b.shape[1]) or not np.isfinite(m).all():
        raise ValueError('Invalid spectral edit')
    result = np.zeros(b.shape, dtype=np.float64)
    for i in range(b.shape[1]):
        result += b[:, i:i+1].astype(np.float64) * m[i]
    return result.astype(b.dtype)


@contextmanager
def spectral_edit(model, matrices):
    import torch
    from adapter_edit import edited_weights, signature
    # Reuse validation and exception-safe restoration of the frozen adapter.
    with edited_weights(model, dict.fromkeys(matrices, 1.0)) as receipt:
        tensors = {n: m.lora_B['default'].weight for n, m in model.named_modules() if n in matrices}
        originals = {n: t.detach().cpu().clone() for n, t in tensors.items()}
        try:
            for n, t in tensors.items():
                t.copy_(torch.from_numpy(apply(originals[n].numpy(), matrices[n])))
            receipt['spectral'] = signature(tensors)
            yield receipt
            if signature(tensors) != receipt['spectral']:
                raise ValueError('Unexpected adapter change')
        finally:
            for n, t in tensors.items():
                t.copy_(originals[n])
