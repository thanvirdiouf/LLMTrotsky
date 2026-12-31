import argparse
import contextlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import adapter_workflow as wf
from evaluate_ghost_source_pair import prompt_tokens, start_chat, token_digest


class ReviewTests(unittest.TestCase):
    def test_median_counts_short_turns_and_includes_boundaries(self):
        def score(*sizes):
            return wf.reply_lengths([dict(answer='word\n' * n, finished=True,
                                          private_channel=False) for n in sizes], len(sizes))
        self.assertEqual(score(5, 20, 250, 400)['median_words'], 135)
        for n in [199, 200, 250, 300, 301]:
            self.assertEqual(score(7, n, 401)['length_target_met'], 200 <= n <= 300)

    def test_length_cannot_pass_on_surviving_replies(self):
        ok = dict(answer='word ' * 250, finished=True, private_channel=False)
        result = wf.reply_lengths([ok, dict(ok, finished=False), dict(ok, private_channel=True),
                                   dict(ok, answer=' ')], 5)
        self.assertEqual(result, dict(words=[250, None, None, None], median_words=250,
                                      complete=1, truncated=1, skipped=1, length_target_met=False))
        self.assertIsNone(wf.reply_lengths([], 5)['median_words'])

    def test_skipped_and_truncated_differ_from_finished(self):
        case = dict(id='challenge', mode='standalone', questions=['Q','Follow?'],
                    points=[['correct premise'], ['explain']], source='document')
        def answer(text, finished):
            return dict(answer=text, finished=finished, private_channel=False)
        pairs = [({1:answer('same',True), 2:answer('private',True)},
                  {1:answer('same',False)})]
        report = wf.review_report([case], pairs, 'Test')
        self.assertIn('2 of 2 turns changed', report)
        self.assertIn('Follow-up skipped', report)
        sheet = wf.grade_sheet([case], pairs)
        with self.assertRaises(ValueError):
            wf.summarize(sheet, sheet)
        grades = json.loads(json.dumps(sheet))
        for row in grades:
            for key in ('baseline','candidate'):
                row[key].update(grades=['missing'],unsupported=False,voice_problem=False)
        self.assertEqual(wf.summarize(grades,sheet)['standalone candidate']['points'],2)
        grades[0]['baseline']['answer_sha256'] = 'stale'
        with self.assertRaises(ValueError):
            wf.summarize(grades,sheet)

    def test_batch_bounds_and_escaping(self):
        cases = [dict(id=str(n),questions=['?']*n,points=[['P']]*n) for n in (1,4,2,3,5)]
        self.assertEqual(list(map(len,wf.batches(cases))),[2,2,1])
        self.assertNotIn('<script>',wf.cell('<script>|'))
        with self.assertRaises(ValueError):
            wf.batches([dict(id='bad',questions=['?'],points=[])])


class DialogueReplayTests(unittest.TestCase):
    def test_five_turn_history_and_stop_boundary(self):
        try:
            from verify_ghost_adapter_run import verify_turns
        except ModuleNotFoundError as exc:
            if exc.name not in ('numpy', 'safetensors'):
                raise
            self.skipTest('Requires the tokenizer environment')
        tokenizer = unittest.mock.Mock()
        tokenizer.apply_chat_template.side_effect = lambda chat, **kw: list(json.dumps(chat).encode())
        questions = list('abcde')
        requests = [dict(system='persona', questions=questions)]
        chat = [dict(role='system', content='persona')]
        turns = {}
        for n, question in enumerate(questions, 1):
            chat.append(dict(role='user', content=question))
            turns[0,n] = dict(prompt_sha256=token_digest(prompt_tokens(tokenizer, chat)),
                              finished=True, private_channel=False, tokens=2, text=str(n))
            chat.append(dict(role='assistant', content=str(n)))
        verify_turns(requests, turns, tokenizer)
        with self.assertRaises(AssertionError):
            verify_turns(requests, {**turns, (0,6): turns[0,5]}, tokenizer)
        with self.assertRaises(AssertionError):
            verify_turns(requests, {**turns, (0,3): dict(turns[0,3], text='changed')}, tokenizer)
        del turns[0,5]
        with self.assertRaises(AssertionError):
            verify_turns(requests, turns, tokenizer)
        turns[0,4].update(finished=False, tokens=256)
        verify_turns(requests, turns, tokenizer)
        turns[0,3].update(private_channel=True, text='')
        with self.assertRaises(AssertionError):
            verify_turns(requests, turns, tokenizer)


class StandaloneThreadTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = unittest.mock.Mock(eos_token_id=0)
        self.tokenizer.apply_chat_template.side_effect = lambda messages, **kw: list(json.dumps(messages).encode())
        self.tokenizer.decode.side_effect = lambda ids, **kw: bytes(i for i in ids if i).decode()
        self.questions = ['Start', 'Go on'] * 5

    def test_replay_binds_each_followup_to_its_own_history(self):
        from standalone_thread import run_thread, verify_thread
        result = run_thread(self.tokenizer, 'persona', self.questions, lambda prompt, turn: [64+turn, 0])
        self.assertEqual(result['stop'], 'complete')
        self.assertEqual(len(result['rows']), 10)
        verify_thread(self.tokenizer, 'persona', self.questions, result)
        altered = run_thread(self.tokenizer, 'persona', self.questions, lambda prompt, turn: [90, 0])
        result['rows'][0] = altered['rows'][0]
        with self.assertRaises(ValueError):
            verify_thread(self.tokenizer, 'persona', self.questions, result)

    def test_replay_requires_real_context_exhaustion(self):
        from standalone_thread import run_thread, verify_thread
        self.tokenizer.apply_chat_template.side_effect = lambda messages, **kw: [1]*(3584 if len(messages)==2 else 3585)
        generate = unittest.mock.Mock(return_value=[65, 0])
        result = run_thread(self.tokenizer, 'persona', self.questions, generate)
        self.assertEqual(result['stop'], 'context')
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(wf.reply_lengths(result['rows'], 10)['skipped'], 9)
        verify_thread(self.tokenizer, 'persona', self.questions, result)
        self.tokenizer.apply_chat_template.side_effect = lambda *a, **kw: [1]*3584
        with self.assertRaises(ValueError):
            verify_thread(self.tokenizer, 'persona', self.questions, result)

    def test_stops_on_invalid_output_and_redacts_private_tokens(self):
        from standalone_thread import run_thread, verify_thread
        for ids, reason in (([65]*512, 'truncated'), ([0], 'empty'), (list(b'<think>hidden')+[0], 'private')):
            with self.subTest(reason=reason):
                result = run_thread(self.tokenizer, 'persona', self.questions, lambda *a: ids)
                self.assertEqual(result['stop'], reason)
                self.assertEqual(len(result['rows']), 1)
                if reason == 'private':
                    self.assertEqual(result['rows'][0]['answer'], '')
                    self.assertNotIn('hidden', str(result))
                    self.assertNotIn(str(ids), str(result))
                verify_thread(self.tokenizer, 'persona', self.questions, result)
                result['rows'].append(result['rows'][0])
                with self.assertRaises(ValueError):
                    verify_thread(self.tokenizer, 'persona', self.questions, result)

    def test_hard_caps_and_missing_eos(self):
        from standalone_thread import run_thread
        for count, ids in [(11, [65,0]), (1,[65]*513), (1,[65]), (1,[0,65,0])]:
            with self.subTest(count=count, length=len(ids)), self.assertRaises(ValueError):
                run_thread(self.tokenizer, 'persona', ['q']*count, lambda *a: ids)


class CollectionTests(unittest.TestCase):
    def test_offline_round_trip(self):
        try:
            from transformers import AutoTokenizer
        except ImportError:
            self.skipTest('Use the project tokenizer environment for the offline integration test')
        source = wf.DEV/'benchmark.json'
        adapter = wf.artifact('expanded')/'adapter'
        if not source.is_file() or not adapter.is_dir():
            self.skipTest('Private development fixtures unavailable')
        tok = AutoTokenizer.from_pretrained(adapter,local_files_only=True)
        with tempfile.TemporaryDirectory() as tmp, patch.object(wf,'DEV',Path(tmp)), contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            shutil.copy(source,root/'benchmark.json')
            args = argparse.Namespace(candidate='expanded',batch=1,suffix_file=None)
            wf.prepare(args)
            directory, = (root/'plans').iterdir()
            spec = wf.read(directory/'plan.json')
            notebook = next((directory/'notebook').glob('*.ipynb')).read_text()
            self.assertNotIn('Requested points',notebook)
            request = argparse.Namespace(plan=directory.name,version=1)

            def simulated_download(run,dest,pattern):
                out=dest/'dev_result'
                out.mkdir()
                (out/'plan.txt').write_text(directory.name)
                for arm in spec['arms']:
                    key=arm['key']
                    data=wf.read(directory/(key+'.json'))
                    folder=out/key
                    folder.mkdir()
                    records=[]
                    for c in data['cases']:
                        history=start_chat(data['persona'],c,c['mode'])
                        for n,q in enumerate(c['questions'],1):
                            history.append(dict(role='user',content=q))
                            ids=prompt_tokens(tok,history)
                            text='fixture'
                            records.append(dict(case=c['id'],turn=n,mode=c['mode'],answer=text,
                                private_channel=False,finished=True,input_tokens=len(ids),
                                output_tokens=2,prompt_sha256=token_digest(ids)))
                            history.append(dict(role='assistant',content=text))
                    path=folder/'answers.jsonl'
                    path.write_text(''.join(json.dumps(r)+'\n' for r in records))
                    (folder/'complete.json').write_bytes(wf.encode(dict(base=wf.BASE,
                        revision=wf.REV,adapter_sha256=wf.ADAPTER,input_sha256=key,
                        answers_sha256=wf.digest(path))))

            with patch.object(wf,'download',side_effect=RuntimeError('offline')):
                with self.assertRaises(RuntimeError):
                    wf.collect(request)
            self.assertFalse((directory/'collected.json').exists())
            with patch.object(wf,'download',side_effect=simulated_download) as get:
                wf.collect(request)
                wf.collect(request)
                self.assertEqual(get.call_count,1)
            self.assertIn('0 of 5 turns changed',(directory/'comparison.md').read_text())
            with self.assertRaises(ValueError):
                wf.collect(argparse.Namespace(plan=directory.name,version=2))
            addition=root/'prompt.txt'
            addition.write_text('Another instruction')
            args.suffix_file=addition
            wf.prepare(args)
            second, = [d for d in (root/'plans').iterdir() if d!=directory]
            self.assertEqual(len(wf.read(second/'plan.json')['scheduled']),1)
            key=spec['arms'][0]['key']
            (root/'cache'/key/'answers.jsonl').write_text('')
            with self.assertRaises(AssertionError):
                wf.collect(request)
