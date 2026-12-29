import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from adapter_prefix import aligned_turns, score_inputs


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.chat = [dict(role=r, content=c) for r, c in
                     zip(['user', 'assistant']*2, ['Q', 'A', 'R', 'B'])]
        self.tok = Mock()
        self.tok.apply_chat_template.side_effect = lambda chat, **kw: [len(chat), 99]
        self.tok.decode.side_effect = lambda ids: chr(ids[0]) + '<|im_end|>'
        self.enc = dict(dropped=False, input_ids=[1,65,0,3,99,66,0],
                        labels=[-100,65,0,-100,-100,66,0], assistant_spans=[
                            dict(message_index=1,start=1,stop=3),
                            dict(message_index=3,start=5,stop=7)])

    def test_only_current_target_is_supervised(self):
        first, last = aligned_turns(self.tok, self.chat, self.enc)
        self.assertEqual(first['original_prefix'], [1])
        self.assertEqual(first['input_ids'], [1,99,65,0])
        self.assertEqual(last['input_ids'], [3,99,66,0])
        self.assertEqual(last['labels'], [-100,-100,66,0])
        self.assertEqual(self.tok.apply_chat_template.call_args.args[0], self.chat[:3])

    def test_rejects_extra_labels_and_overflow(self):
        self.enc['labels'][0] = 1
        with self.assertRaises(ValueError):
            aligned_turns(self.tok, self.chat, self.enc)
        self.enc['labels'][0] = -100
        self.tok.apply_chat_template.side_effect = lambda *a, **k: [1]*1023
        with self.assertRaises(ValueError):
            aligned_turns(self.tok, self.chat, self.enc)

    def test_score_inputs_shift_without_exposing_next_token(self):
        case = dict(case='a',plain=[1],chat=[1,99],target=[3,4,248046])
        a, b = score_inputs(case)
        self.assertEqual((a[1], b[1]), ([1,3,4], [1,99,3,4]))
        self.assertEqual(a[0]['target_sha256'], b[0]['target_sha256'])
        self.assertNotEqual(a[0]['input_sha256'], b[0]['input_sha256'])
        with self.assertRaises(ValueError):
            list(score_inputs(dict(case, target=[3,4,5])))


class CalibrationTests(unittest.TestCase):
    def test_update_order_budget_and_numeric_guards(self):
        import random
        from calibration_pilot import verify_log
        ids = list(map(str, range(18)))
        shuffled = ids.copy()
        random.Random(42).shuffle(shuffled)
        log = [dict(id=name, step=i, lr=2e-5, loss=2., norm=1.)
               for i, name in enumerate(shuffled, 1)]
        verify_log(ids, log)
        for bad in [log[:-1], log[::-1], log + log[:1]]:
            with self.assertRaises(ValueError):
                verify_log(ids, bad)
        for field, value in [('lr', 1e-4), ('step', 0), ('id', 'new'),
                             ('loss', float('nan')), ('norm', 0), ('norm', float('inf'))]:
            with self.assertRaises(ValueError):
                verify_log(ids, [{**log[0], field: value}] + log[1:])


class DepthTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Mock(eos_token_id=99)
        self.tokenizer.decode.side_effect = lambda ids: ''.join(map(chr, ids[:-1]))+'<|im_end|>'
        self.tokenizer.apply_chat_template.side_effect = lambda m, **kw: [1]*1050+[len(m)]
        self.rows = [dict(id='one', messages=[dict(role=r, content=c) for r,c in
                         zip(['user','assistant']*2,['Q','A','R','BC'])])]
        self.encoded = dict(dropped=False, input_ids=[1,65,99,3,66,67,99],
                            labels=[-100,65,99,-100,66,67,99], supervised_tokens=5,
                            assistant_spans=[dict(message_index=1,start=1,stop=3),
                                             dict(message_index=3,start=4,stop=7)])

    def prepare(self):
        from depth_training import prepare
        return prepare(self.tokenizer, self.rows, Mock(return_value=self.encoded))

    def test_history_and_shifted_prediction(self):
        from depth_training import shifted_inputs, plan
        data = self.prepare()
        self.assertEqual([t['length'] for t in plan(data)[0]['turns']], [1053,1054])
        first, second = shifted_inputs(data[0][1])
        self.assertEqual(first, ([1]*1051+[65], [65,99], 2/5))
        self.assertEqual(second, ([1]*1050+[3,66,67], [66,67,99], 3/5))
        self.assertEqual(self.tokenizer.apply_chat_template.call_args.args[0], self.rows[0]['messages'][:3])
        self.tokenizer.apply_chat_template.side_effect = lambda m,**kw: [8]*1051
        self.assertNotEqual(plan(data), plan(self.prepare()))

    def test_no_partial_or_duplicate_supervision(self):
        from copy import deepcopy
        original = deepcopy(self.encoded)
        for change in [dict(dropped=True), dict(supervised_tokens=4),
                       dict(assistant_spans=original['assistant_spans'][1:]),
                       dict(labels=[42,65,99,-100,66,67,99])]:
            self.encoded = dict(original, **change)
            with self.assertRaises(ValueError):
                self.prepare()
        self.encoded = original
        self.rows *= 2
        with self.assertRaises(ValueError):
            self.prepare()

    def test_replay_and_reply_limits(self):
        self.tokenizer.apply_chat_template.side_effect = lambda m,**kw: [1]*1534
        with self.assertRaisesRegex(ValueError,'budget'):
            self.prepare()
        self.tokenizer.apply_chat_template.side_effect = lambda m,**kw: [1]*1533
        self.prepare()
        self.tokenizer.apply_chat_template.side_effect = lambda m,**kw: [1]
        self.encoded['assistant_spans'][0]['stop'] = 514
        self.encoded['labels'] = [-100]+[65]*512+[99]
        with self.assertRaisesRegex(ValueError,'budget'):
            self.prepare()

    def test_fit_accumulates_each_turn_once(self):
        import json
        import tempfile
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch
        from depth_training import ADAPTER, fit, plan
        torch = MagicMock()
        torch.autocast.return_value = nullcontext()
        torch.tensor.side_effect = lambda ids, **kw: SimpleNamespace(device='cuda:0', ids=ids)
        weights = []
        loss = MagicMock()
        loss.__mul__.side_effect = lambda weight: weights.append(weight) or Mock(item=lambda: 2*weight)
        torch.nn.functional.cross_entropy.return_value = loss
        torch.nn.utils.clip_grad_norm_.return_value.item.return_value = 1.
        param = Mock()
        opt = torch.optim.AdamW.return_value
        opt.state = {param: {'step': Mock(item=lambda: 1)}}
        model = MagicMock()
        tokenizer = self.tokenizer
        masks = Mock(encode_assistant_example=Mock(return_value=self.encoded))
        expected = plan(self.prepare())
        with tempfile.TemporaryDirectory() as tmp, patch('depth_training.digest', return_value=ADAPTER), \
             patch('calibration_pilot.check_loaded', return_value=[param]), \
             patch.dict(sys.modules, torch=torch, training_masks=masks):
            out = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'frozen plan'):
                fit(model, tokenizer, None, self.rows, out, [], 2e-5)
            opt.zero_grad.assert_not_called()
            fit(model, tokenizer, None, self.rows, out, expected, 2e-5)
            log = json.loads((out/'training.jsonl').read_text())
        self.assertEqual(weights, [2/5, 3/5])
        self.assertEqual([c.kwargs['logits_to_keep'] for c in model.call_args_list], [2, 3])
        self.assertEqual([c.args[1].ids for c in torch.nn.functional.cross_entropy.call_args_list],
                         [[65, 99], [66, 67, 99]])
        self.assertEqual(torch.amp.GradScaler.return_value.scale.return_value.backward.call_count, 2)
        torch.amp.GradScaler.return_value.step.assert_called_once_with(opt)
        self.assertEqual(log['loss'], 2.)
        model.save_pretrained.assert_called_once()


class DepthMemoryTests(unittest.TestCase):
    def setUp(self):
        self.plan = [dict(id='a', turns=[dict(length=1300, supervised=70)]),
                     dict(id='b', turns=[dict(length=800, supervised=300),
                                         dict(length=1340, supervised=290)])]

    def test_probe_needs_both_peak_shapes(self):
        from depth_memory import select
        self.assertEqual(select(self.plan), self.plan[1])
        self.plan[0]['turns'][0]['supervised'] = 400
        with self.assertRaises(ValueError):
            select(self.plan)

    def test_incomplete_or_changed_probe_fails(self):
        from depth_memory import verify
        expected = self.plan[1]
        report = dict(plan='abc', turns=expected, unchanged=True, gradients=496,
                      norm=2., loss=3., gpu='Tesla T4', total=15<<30, reserved=12<<30,
                      allocated=11<<30, moments=2*80000000, free=2<<30)
        verify(report, 'abc', expected)
        for changes in [dict(plan='stale'), dict(turns=self.plan[0]), dict(unchanged=False),
                        dict(loss=float('nan')), dict(norm=0), dict(gradients=495),
                        dict(allocated=13<<30), dict(moments=0), dict(gpu='CPU')]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                verify({**report, **changes}, 'abc', expected)


class DepthPilotTests(unittest.TestCase):
    def test_require_exact_order_finite_gradients_and_measured_memory(self):
        from depth_pilot import verify_training
        plan = [dict(id=str(i)) for i in range(12)]
        log = [dict(id=str(i), step=i+1, lr=2e-5, loss=2., norm=1.) for i in range(12)]
        mem = dict(gpu='Tesla T4', total=15, allocated=9, reserved=10, free=4)
        verify_training(plan, log, mem)
        for bad in (log[:-1], log[::-1], log + log[:1]):
            with self.assertRaises(ValueError):
                verify_training(plan, bad, mem)
        for change in (dict(step=2), dict(id='other'), dict(lr=1e-4),
                       dict(loss=float('nan')), dict(norm=float('inf')), dict(norm=0)):
            with self.assertRaises(ValueError):
                verify_training(plan, [dict(log[0], **change)] + log[1:], mem)
        for change in (dict(gpu='CPU'), dict(allocated=11), dict(reserved=16), dict(free=-1)):
            with self.assertRaises(ValueError):
                verify_training(plan, log, dict(mem, **change))

    def test_preserve_short_turn_and_separate_incomplete_answers(self):
        from depth_pilot import metrics
        ok = dict(answer='very short', finished=True, private_channel=False)
        result = metrics([ok, dict(ok, finished=False), dict(ok, answer=''),
                          dict(ok, answer='', private_channel=True)])
        self.assertEqual(result['median_words'], 2)
        for key in ('complete', 'truncated', 'private', 'empty', 'skipped'):
            self.assertEqual(result[key], 1)
        self.assertFalse(result['length_target_met'])
