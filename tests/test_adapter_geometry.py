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


class DepthInitializationTests(unittest.TestCase):
    def test_fresh_start_depends_only_on_shape_and_seed(self):
        from depth_initialization import initial_factors, fingerprint
        shapes = {f'{layer}.lora_{part}.weight': shape for layer in ('a', 'b')
                  for part, shape in [('A', (8, 16)), ('B', (12, 8))]}
        first = dict(initial_factors(shapes))
        again = dict(initial_factors(dict(reversed(list(shapes.items())))))
        self.assertEqual(fingerprint(first), fingerprint(again))
        self.assertEqual(set(first), set(shapes))
        for name, x in first.items():
            self.assertEqual(x.shape, shapes[name])
            self.assertEqual(x.dtype, np.float32)
            if 'lora_A' in name:
                self.assertGreater(np.abs(x).max(), 0)
                self.assertLessEqual(np.abs(x).max(), .25)
            else:
                self.assertFalse(x.any())
        self.assertFalse(np.array_equal(first['a.lora_A.weight'], first['b.lora_A.weight']))
        again['a.lora_B.weight'][0,0] = 1
        self.assertNotEqual(fingerprint(first), fingerprint(again))

    def test_reject_unpaired_wrong_rank_or_non_adapter_keys(self):
        from depth_initialization import initial_factors
        a, b = 'q.lora_A.weight', 'q.lora_B.weight'
        for shapes in ({}, {a:(8,4)}, {a:(8,4), b:(4,7)}, {a:(8,4),b:(4,8),'bias':(4,)}):
            with self.assertRaises(ValueError):
                list(initial_factors(shapes))

    def test_readback_detects_a_stale_control_factor(self):
        from depth_initialization import initial_factors, fingerprint, reset_adapter

        class Factor:
            requires_grad, dtype, device = True, np.float32, 'cuda:0'

            def __init__(self, shape):
                self.shape = shape
                self.value = np.ones(shape, dtype=self.dtype)

            def copy_(self, value):
                self.value[:] = value

            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self.value

        shapes = {f'{i}.lora_{part}.weight': shape for i in range(248)
                  for part, shape in [('A', (8, 2)), ('B', (3, 8))]}
        params = {k.replace('.weight', '.default.weight'): Factor(v) for k,v in shapes.items()}
        model = SimpleNamespace(named_parameters=params.items)
        torch = SimpleNamespace(float32=np.float32, no_grad=nullcontext, from_numpy=lambda x: x)
        expected = fingerprint(dict(initial_factors(shapes)))
        with patch.dict(sys.modules, torch=torch):
            self.assertEqual(reset_adapter(model, expected), expected)
            stale = params['8.lora_B.default.weight']
            stale.value.fill(1)
            stale.copy_ = lambda _: None
            with self.assertRaisesRegex(ValueError, 'differs'):
                reset_adapter(model, expected)
