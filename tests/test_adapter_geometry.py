from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from adapter_edit import edited_weights
try:
    import numpy as np
    from adapter_geometry import compare, inner
except ModuleNotFoundError as exc:
    if exc.name not in ('numpy', 'safetensors'):
        raise
    raise unittest.SkipTest('Run with the project tokenizer environment') from exc


class GeometryTests(unittest.TestCase):
    def test_gguf_base_layout(self):
        from verify_gguf_adapter import check_base_layout
        name = 'blk.0.attn_qkv.weight'
        expected = {name: (4096, 8192)}
        tensor = SimpleNamespace(name=name, shape=[4096, 8192])
        reader = SimpleNamespace(tensors=[tensor], fields={
            'general.architecture': SimpleNamespace(contents=lambda: 'qwen35')})
        check_base_layout(reader, expected)
        tensor.shape.reverse()
        with self.assertRaisesRegex(ValueError, 'dimensions'):
            check_base_layout(reader, expected)
        tensor.name = 'blk.0.attn_qkv_gate.weight'
        tensor.shape.reverse()
        with self.assertRaisesRegex(ValueError, 'split base tensor'):
            check_base_layout(reader, expected)

    def test_gguf_value_head_order(self):
        from verify_gguf_adapter import restore_hf_order
        heads = np.arange(32 * 128 * 2).reshape(32, 128, 2)
        order = np.r_[0:32:2, 1:32:2]
        original = heads.reshape(-1, 2)
        tiled = heads[order].reshape(-1, 2)
        qk = -original - 1
        for module, a, b, expected_a, expected_b in (
            ('linear_attn.in_proj_qkv', qk.T, np.vstack([qk, tiled]),
             qk.T, np.vstack([qk, original])),
            ('linear_attn.in_proj_z', qk.T, tiled, qk.T, original),
            ('linear_attn.in_proj_a', qk.T, heads[order, 0], qk.T, heads[:, 0]),
            ('linear_attn.in_proj_b', qk.T, heads[order, 0], qk.T, heads[:, 0]),
            ('linear_attn.out_proj', tiled.T, qk, original.T, qk),
            ('self_attn.q_proj', tiled.T, tiled, tiled.T, tiled),
        ):
            with self.subTest(module=module):
                ga, gb = restore_hf_order(module, a, b)
                np.testing.assert_array_equal(ga, expected_a)
                np.testing.assert_array_equal(gb, expected_b)

    def test_spectral_edit_matches_dense_svd(self):
        from adapter_spectrum import transform, apply
        rng = np.random.default_rng(27)
        a = rng.normal(size=(4, 13)).astype('float32')
        b = rng.normal(size=(11, 4)).astype('float32')
        original = b.copy()
        matrix, share = transform(a, b)
        u, s, vt = np.linalg.svd(b.astype(float) @ a, full_matrices=False)
        norm = np.linalg.norm(s)
        self.assertAlmostEqual(share, (s[0]/norm)**2)
        s[0] *= 0.5
        target = (u * s) @ vt * (0.5 * norm / np.linalg.norm(s))
        actual = apply(b, matrix.tolist()).astype(float) @ a
        np.testing.assert_allclose(actual, target, atol=1e-6)
        np.testing.assert_array_equal(b, original)
        with self.assertRaises(ValueError):
            transform(a, b*0)
        with self.assertRaises(ValueError):
            apply(b, np.eye(3))

    def test_effective_update(self):
        rng = np.random.default_rng(5)
        a, b = rng.normal(size=(2, 5)), rng.normal(size=(7, 2))
        c, d = rng.normal(size=(3, 5)), rng.normal(size=(7, 3))
        ref, cur = (a,b,2), (c,d,0.5)
        self.assertAlmostEqual(inner(ref,cur), np.sum((2*b@a)*(0.5*d@c)))
        key = 'model.layers.0.mlp.gate_proj'
        stats = compare({key:ref}, {key:cur})['all']
        self.assertAlmostEqual(stats['distance'], np.linalg.norm(2*b@a-0.5*d@c))
        self.assertAlmostEqual(stats['rms'], np.sqrt(np.mean((0.5*d@c)**2)))
        equal = compare({key:ref}, {key:(a*2,b/2,2)})['all']
        self.assertAlmostEqual(equal['distance'], 0)
        self.assertAlmostEqual(equal['cosine'], 1)

    def test_restore_after_failed_generation(self):
        class Tensor(np.ndarray):
            def detach(self): return self
            def cpu(self): return self
            def contiguous(self): return self
            def numpy(self): return self
            def clone(self): return self.copy()
            def mul_(self, x): self *= x
            def copy_(self, other): self[:] = other

        def layer(i):
            weight = np.array([i+1], dtype=np.float32).view(Tensor)
            return SimpleNamespace(lora_B={'default':SimpleNamespace(weight=weight)},
                                   active_adapters=['default'], merged=False, disable_adapters=False,
                                   scaling={'default':2.0}, r={'default':8}, lora_alpha={'default':16})
        layers = {f'model.layers.{i}.proj':layer(i) for i in range(248)}
        model = SimpleNamespace(training=False, parameters=lambda:[], named_modules=layers.items)
        fake = SimpleNamespace(no_grad=nullcontext, equal=np.array_equal)
        with patch.dict(sys.modules, torch=fake):
            with self.assertRaises(ValueError):
                with edited_weights(model, {}):
                    self.fail('Incomplete edit accepted')
            with self.assertRaisesRegex(RuntimeError,'interrupted'):
                with edited_weights(model,dict.fromkeys(layers,0.5)) as receipt:
                    self.assertNotEqual(receipt['edited'], receipt['before'])
                    raise RuntimeError('interrupted')
            self.assertEqual(receipt['before'], receipt['restored'])
