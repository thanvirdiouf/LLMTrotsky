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
