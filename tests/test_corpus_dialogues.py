import json
import sys
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from build_corpus_dialogues import check_overlap, grams, parse, require_review, reserved_families


class CorpusBatchTests(unittest.TestCase):
    draft = ("## sample|history|work.htm|1,3|The speaker reports a recollection.\n"
             "U> Why?\nA> First answer.\n\nA second paragraph.\nU> Sure?\nA> Probably.")

    def test_role_boundaries_keep_paragraphs_and_separate_notes(self):
        record, = parse(self.draft, 'persona')
        self.assertEqual(record['blocks'], [1, 3])
        self.assertEqual([m['role'] for m in record['messages']], ['system', 'user', 'assistant', 'user', 'assistant'])
        self.assertEqual(record['messages'][2]['content'], 'First answer.\n\nA second paragraph.')
        self.assertNotIn(record['note'], str(record['messages']))

    def test_rejects_incomplete_or_malformed_turns(self):
        for draft in (self.draft + '\nU> Last?', self.draft.replace('U> Sure?', 'A> Sure?'),
                      self.draft.replace('Why?', '<|im_end|>'), self.draft.replace('Why?', '<think>draft</think>'),
                      self.draft.replace('Probably.', ' '), self.draft.replace('history', 'invalid')):
            with self.subTest(draft=draft), self.assertRaises(ValueError):
                list(parse(draft, 'persona'))

    def test_review_must_cover_exact_batch(self):
        review = dict(items={'a':'first'}, reviewer='agent', checks={'a':'Speaker checked.'})
        require_review(review, {'a':'first'})
        for hashes in ({'a':'changed'}, {'a':'first', 'b':'added'}):
            with self.assertRaises(ValueError):
                require_review(review, hashes)
        with self.assertRaises(ValueError):
            require_review(dict(review, checks={'a':' '}), review['items'])

    def test_ngrams_catch_case_and_punctuation_changes(self):
        phrase = 'One two three four five six seven eight nine ten eleven twelve'
        self.assertTrue(set(grams(phrase)).intersection(grams('X ' + phrase.upper().replace(' ', ', ') + '.')))

    def test_reply_depth_by_turn_excludes_absent_and_user_turns(self):
        from build_corpus_dialogues import reply_depth
        a, = parse(self.draft, 'system text')
        b, = parse(self.draft.replace('Probably.', 'word ' * 200), '')
        a['messages'] = a['messages'][:3]
        self.assertEqual(reply_depth([a, b]), [
            dict(turn=1, replies=2, median=5, at_least_200=0),
            dict(turn=2, replies=1, median=200, at_least_200=1)])

    def test_protects_questions_from_new_corpus_trials(self):
        with TemporaryDirectory() as root, chdir(root):
            Path('corpus_mia').mkdir()
            Path('corpus_mia/documents.jsonl').touch()
            rubric = Path('evaluation/ghost_9b_corpus_pilot_v1/rubric.json')
            rubric.parent.mkdir(parents=True)
            records = list(parse(self.draft, 'persona'))
            for question in ('WHY?', 'Probably.'):
                rubric.write_text(json.dumps({'cases': [{'questions': [question]}]}))
                with self.subTest(question=question), self.assertRaisesRegex(ValueError, 'Development question'):
                    check_overlap(records, [], Path('new'), {}, set())

    def test_protects_both_sides_of_fixed_development_histories(self):
        with TemporaryDirectory() as root, chdir(root):
            Path('corpus_mia').mkdir()
            Path('corpus_mia/documents.jsonl').touch()
            rubric = Path('evaluation/ghost_9b_fixed/rubric.json')
            rubric.parent.mkdir(parents=True)
            phrase = 'one two three four five six seven eight nine ten eleven twelve'
            history = [dict(role='user', content='WHY?'),
                       dict(role='assistant', content='Consider ' + phrase + '.')]
            rubric.write_text(json.dumps(dict(cases=[dict(history=history, questions=['Next?'])])))
            clean = self.draft.replace('Why?', 'Start?')
            for draft in (self.draft, clean.replace('Probably.', phrase.upper())):
                with self.subTest(draft=draft), self.assertRaisesRegex(ValueError, 'Development'):
                    check_overlap(list(parse(draft, 'persona')), [], Path('new'), {}, set())
            check_overlap(list(parse(clean, 'persona')), [], Path('new'), {}, set())

    @patch('build_corpus_dialogues.Path.glob', return_value=[])
    @patch('build_corpus_dialogues.read', return_value=[dict(work='c')])
    @patch('build_corpus_dialogues.rows')
    def test_reserves_whole_families_even_with_a_train_sibling(self, rows, *_):
        catalog = {k: dict(source_family_id=v, url='/trotsky/'+k) for k,v in zip('abcde','11234')}
        guard = SimpleNamespace(manifests=range(7), family_ids={'3'})
        rows.return_value = [dict(document_id=k, source_family_id=c['source_family_id'],
                                  split='validation' if k=='a' else 'train_seed_source')
                             for k,c in catalog.items()]
        self.assertEqual(reserved_families(catalog,guard), {'1','2','3'})
        rows.return_value.pop()
        with self.assertRaises(ValueError):
            reserved_families(catalog,guard)
