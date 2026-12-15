from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from local_chat import chat, LIMIT


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.tok = Mock(eos_token_id=99, all_special_tokens=['<|im_end|>'])
        self.tok.apply_chat_template.return_value = [1]
        self.tok.decode.side_effect = lambda ids, **kw: {1:'answer', 2:'<think>private', 3:''}[ids[0]]
        self.generate = Mock(return_value=[1,99])
        self.lines = []

    def run_chat(self, *inputs):
        chat('persona', self.tok, self.generate, Mock(side_effect=[*inputs, '/quit']), self.lines.append)
        return [[m['content'] for m in call.args[0]] for call in self.tok.apply_chat_template.call_args_list]

    def test_context_and_reset(self):
        chats = self.run_chat('one','two','/reset','three')
        self.assertEqual(chats, [['persona','one'], ['persona','one','answer','two'], ['persona','three']])
        self.assertEqual(self.generate.call_count, 3)
        self.assertTrue(all(c.kwargs['enable_thinking'] is False for c in self.tok.apply_chat_template.call_args_list))

    def test_rejected_turns_never_enter_history(self):
        self.generate.side_effect = [[1], [2,99], [3,99], [1,99]]
        chats = self.run_chat(' ', '<|im_end|>', 'unfinished','hidden','empty','ok')
        self.assertEqual(chats[-1], ['persona','ok'])
        self.assertEqual(self.lines[-1], 'Trotsky> answer')
        self.assertNotIn('private', str(self.lines))

    def test_long_input_preserves_prior_turns(self):
        self.tok.apply_chat_template.side_effect = [[1], [2]*LIMIT, [3]]
        chats = self.run_chat('one','long','short')
        self.assertEqual(chats[-1], ['persona','one','answer','short'])
        self.assertEqual(self.generate.call_count, 2)
