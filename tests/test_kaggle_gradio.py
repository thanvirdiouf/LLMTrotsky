from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import kaggle_gradio as client


class NotebookTests(unittest.TestCase):
    def test_server_restricted_to_kaggle_session(self):
        valid = f'https://{client.HOST}/k/123/example-token/proxy'
        self.assertEqual(client.server_url(valid + '/'), valid)
        for url in [valid.replace('https:', 'http:'), valid + '?token=x',
                    valid.replace('/k/', '.example/k/'), valid.replace('/k/', '@example.org/k/'),
                    valid.replace('123', '..'), valid + '/api/kernels']:
            with self.assertRaises(ValueError):
                client.server_url(url)

    def test_question_is_data(self):
        import json
        text = '")\nraise ValueError()\n#\u2028π'
        ask = Mock(return_value='reply')
        with patch('builtins.print'):
            exec(client.question_cell(text), dict(ask=ask, json=json))
        ask.assert_called_once_with(text)

    def test_reset_and_failed_turn(self):
        kernel = Mock()
        kernel.ask.side_effect = ['Trotsky> A.', 'Incomplete.', 'Conversation cleared.']
        _, history, _ = client.respond('Hello', [], kernel)
        self.assertEqual(history[-1]['content'], 'A.')
        self.assertEqual(client.respond('More', history, kernel), ('More', history, 'Incomplete.'))
        self.assertEqual(client.respond('/reset', history, kernel)[1], [])

    def test_errors_do_not_echo_session_secret(self):
        with patch.object(client, 'Kernel') as constructor:
            kernel = constructor.return_value
            kernel.start.side_effect = RuntimeError('secret')
            value, state, status = client.connect('secret', None)
            self.assertEqual(value, '')
            self.assertIsNone(state)
            self.assertNotIn('secret', status)
            kernel.close.assert_called_once()
