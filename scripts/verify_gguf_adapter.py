"""Compare the split-projection Qwen3.5-9B GGUF LoRA with the private PEFT ZIP."""
from pathlib import Path
import argparse

import numpy as np

from adapter_geometry import read_adapter
from evaluate_ghost_source_pair import ADAPTER

NAMES = {
    'mlp.up_proj': 'ffn_up', 'mlp.gate_proj': 'ffn_gate', 'mlp.down_proj': 'ffn_down',
    'self_attn.q_proj': 'attn_q', 'self_attn.k_proj': 'attn_k',
    'self_attn.v_proj': 'attn_v', 'self_attn.o_proj': 'attn_output',
    'linear_attn.in_proj_a': 'ssm_alpha', 'linear_attn.in_proj_b': 'ssm_beta',
    'linear_attn.in_proj_qkv': 'attn_qkv', 'linear_attn.in_proj_z': 'attn_gate',
    'linear_attn.out_proj': 'ssm_out',
}


def restore_hf_order(module, a, b):
    """Undo llama.cpp's tiled order of 32 value heads in 16 key-head groups."""
    def untile(rows, width):
        return rows.reshape(2, 16, width, -1).swapaxes(0, 1).reshape(rows.shape)

    if module == 'linear_attn.in_proj_qkv':
        # Q and K each have 16 heads of width 128. Only V was permuted.
        b = np.concatenate([b[:4096], untile(b[4096:], 128)])
    elif module == 'linear_attn.in_proj_z':
        b = untile(b, 128)
    elif module in ('linear_attn.in_proj_a', 'linear_attn.in_proj_b'):
        b = untile(b, 1)
    elif module == 'linear_attn.out_proj':
        a = untile(a.T, 128).T
    return a, b


def check_base_layout(reader, expected):
    """Check one unsharded base by tensor metadata only. Cannot prove revision."""
    if reader.fields['general.architecture'].contents() != 'qwen35':
        raise ValueError('Expected Qwen3.5 architecture')
    shapes = {t.name: tuple(t.shape) for t in reader.tensors}
    for name, shape in expected.items():
        if shapes.get(name) != shape:
            raise ValueError(f'Expected split base tensor {name} with GGUF dimensions {shape}')


def verify(archive, gguf_file, base=None):
    from gguf import GGUFReader

    sha, pairs = read_adapter(archive)
    if sha != ADAPTER:
        raise ValueError('Expected the frozen expanded adapter')
    reader = GGUFReader(gguf_file)
    expected = {'general.architecture': 'qwen35', 'general.type': 'adapter',
                'adapter.type': 'lora', 'adapter.lora.alpha': 16.0}
    for name, value in expected.items():
        if reader.fields[name].contents() != value:
            raise ValueError(f'Unexpected {name}')
    tensors = {t.name: t.data for t in reader.tensors}
    if len(tensors) != len(reader.tensors) or len(tensors) != 496:
        raise ValueError('Unexpected or repeated tensors')
    layout = {}
    for name, (a, b, scale) in pairs.items():
        layer, module = name.split('.layers.')[1].split('.', 1)
        weight = f'blk.{layer}.{NAMES[module]}.weight'
        layout[weight] = (a.shape[1], b.shape[0])
        prefix = weight + '.lora_'
        ga, gb = restore_hf_order(module, tensors.pop(prefix+'a'), tensors.pop(prefix+'b'))
        if scale != 2 or ga.shape[0] != 8 or gb.shape[1] != 8:
            raise ValueError(f'Scaling mismatch for {name}')
        for original, restored in ((a, ga), (b, gb)):
            if (original.shape != restored.shape or original.dtype != restored.dtype
                    or original.tobytes() != restored.tobytes()):
                raise ValueError(f'Factor mismatch for {name}')
    if tensors:
        raise ValueError('Unmatched tensors')
    if base is not None:
        check_base_layout(GGUFReader(base), layout)
    return len(pairs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('gguf', type=Path)
    parser.add_argument('--base', type=Path, help='Optional single-file base GGUF for a layout check')
    args = parser.parse_args()
    print(verify(args.archive, args.gguf, args.base), 'projection pairs matched')
