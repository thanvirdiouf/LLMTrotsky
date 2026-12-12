import copy
from datetime import date
import hashlib
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from build_ghost_chat import build,historical_additions
from grounded_chat import fingerprint
from ghost_chat import GhostChat,initial_state,claims_for_trace,request,normalize_prose_format
from grounded_chat_v2 import CHECKS, EvidenceError
from ghost_chat import load_active, validate_segments, render, plan_response_budget
from ghost_evidence import evidence_view, render_evidence, literal


class GhostSourceTest(unittest.TestCase):
    def test_expansion_is_separate_and_preserves_dates_and_prediction_status(self):
        active_before=(ROOT/'config/active_chat.json').read_bytes()
        _,old,old_ledger=build(source_plan=Path('config/ghost_source_plan_v1.json'))
        profile,new,ledger=build(source_plan=Path('config/ghost_source_plan_v2.json'))
        self.assertEqual(profile['reference_date'],'2026-10-26')
        self.assertEqual((len(new['packets']),len(ledger['claims'])),(10,39))
        packets={p['id']:p for p in new['packets']}
        for packet in old['packets']:self.assertEqual(packet,packets[packet['id']])
        radio=packets['radio_science']
        self.assertEqual([b['block_id'] for b in radio['blocks']],[25,26,27,28])
        self.assertEqual(radio['composition_date_interval']['latest'],'1926-03-01')
        self.assertNotIn('Publisher’s Introduction',' '.join(b['text'] for b in radio['blocks']))
        ilo=packets['ilo_genai_2025']
        self.assertEqual(ilo['composition_date_evidence'][0]['kind'],'publication_date')
        self.assertEqual(ilo['composition_date_interval']['latest'],'2025-05-20')
        self.assertEqual(ilo['observed_date'],'2026-10-26')
        cards={c['id']:c for c in ledger['claims']}
        for claim in old_ledger['claims']:self.assertEqual(claim,cards[claim['id']])
        self.assertEqual(cards['radio_war_prediction']['status'],'prediction')
        self.assertEqual(cards['ilo_transformation_assessment']['status'],'prediction')
        self.assertEqual(cards['ilo_adoption_limit']['status'],'explicit_limit')
        self.assertEqual((ROOT/'config/active_chat.json').read_bytes(),active_before)
        bot=GhostChat(profile,new,ledger)
        trace=bot.retriever.retrieve('How would you assess the ILO GenAI exposure estimate?',initial_state(new,ledger))
        self.assertEqual({m['packet']['id'] for m in trace['matches']},{'ilo_genai_2025','radio_science'})
        data=json.loads(request('select',profile,'What does the ILO estimate?',trace,claims_for_trace(ledger,trace),[],initial_state(new,ledger))['messages'][1]['content'])
        ilo_input=next(p for p in data['source_packets'] if p['id']=='ilo_genai_2025')
        self.assertEqual(ilo_input['composition_date_evidence'][0]['kind'],'publication_date')
        self.assertIn('not an observed job-loss count',ilo_input['context_boundary'])

    def test_additional_historical_raw_bytes_must_match_the_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);corpus=root/'corpus_mia';corpus.mkdir()
            raw=b'reviewed fixture';digest=hashlib.sha256(raw).hexdigest()
            block={'block_id':1,'role':'body_candidate','text':'A source argument.'}
            doc={'document_id':'fixture','source_sha256':digest,'source_html':'fixture.html',
                 'blocks':[block],'composition_date_interval':{'latest':'1926-03-01'},
                 'composition_date_evidence':[],'metadata_fields_raw':{},'title':'Fixture','url':'https://example.org'}
            (corpus/'fixture.html').write_bytes(raw)
            (corpus/'documents.jsonl').write_text(json.dumps(doc)+'\n')
            (corpus/'catalog.jsonl').write_text(json.dumps({'document_id':'fixture','source_family_id':'fixture'})+'\n')
            source={'id':'fixture','document_id':'fixture','author':'Fixture author','source_sha256':digest,
                    'block_ids':[1],'blocks_sha256':fingerprint([block]),'annotations':[],
                    'context_boundary':'Complete fixture','aliases':['fixture'],'claims':[]}
            path=root/'extra.json';path.write_text(json.dumps({'review':'Fixture','sources':[source]}))
            self.assertEqual(len(historical_additions(root,path,date(2026,10,26))[0]),1)
            (corpus/'fixture.html').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'raw source changed'):
                historical_additions(root,path,date(2026,10,26))

    def test_publication_and_update_dates_cannot_be_conflated(self):
        modern=json.loads((ROOT/'config/ghost_contemporary_sources_v2.json').read_text())
        plan=json.loads((ROOT/'config/ghost_source_plan_v2.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            temp=Path(tmp);path=temp/'modern.json';plan['contemporary_sources_file']=str(path)
            spec=temp/'plan.json';spec.write_text(json.dumps(plan))
            ambiguous=copy.deepcopy(modern)
            ambiguous['sources'][-1]['updated_date']='2025-05-20'
            path.write_text(json.dumps(ambiguous))
            with self.assertRaisesRegex(ValueError,'one explicit publication or update date'):
                build(source_plan=spec)
            future=copy.deepcopy(modern);future['sources'][-1]['observed_date']='2026-10-27'
            path.write_text(json.dumps(future))
            with self.assertRaisesRegex(ValueError,'future-dated'):
                build(source_plan=spec)

    def test_study_only_followup_excludes_old_political_context_from_display(self):
        profile,collection,ledger=build(source_plan=Path('config/ghost_source_plan_v2.json'))
        bot=GhostChat(profile,collection,ledger);state=initial_state(collection,ledger)
        state['active_packet_ids']=['ilo_genai_2025','radio_science']
        state['interpretation_basis_claim_ids']=['radio_social_control']
        calls=[]
        def generate(messages):
            calls.append(messages)
            if len(calls)==1:out={'claim_ids':['ilo_exposure_estimate','radio_social_control']}
            else:
                segment=json.loads(messages[1]['content'])['candidate_segments'][0]
                self.assertEqual(segment['claim_ids'],['ilo_exposure_estimate'])
                out={'verdicts':[{'id':'s1','reason':'Synthetic source-scope fixture',**{k:True for k in CHECKS}}]}
            return {'response':json.dumps(out),'finish_reason':'stop'}
        result=bot.answer('Now give only the dated study findings, without your political interpretation.',generate,state=state)
        self.assertEqual(result['application_excluded_context_claim_ids'],['radio_social_control'])
        self.assertNotIn('[radio_science]',result['response'])
        cards={c['id']:c for c in ledger['claims'] if c['id']=='ilo_adoption_limit'}
        normalized,actions=normalize_prose_format({'interpretation':'I distinguish "potential exposure" [ilo_genai_2025] from certainty.\nI would ask who controls adoption.'},cards)
        self.assertEqual(normalized['interpretation'],'I distinguish *potential exposure* from certainty. I would ask who controls adoption.')
        self.assertTrue(actions)
        self.assertFalse(result['state_after']['interpretation_basis_claim_ids'])

    def test_model_classifies_new_study_only_wording_and_brief_canonical_facts(self):
        profile,collection,ledger=build(source_plan=Path('config/ghost_source_plan_v2.json'))
        bot=GhostChat(profile,collection,ledger);state=initial_state(collection,ledger)
        state['active_packet_ids']=['ilo_genai_2025','radio_science'];state['interpretation_basis_claim_ids']=['radio_social_control']
        calls=[]
        def generate(messages):
            calls.append(messages)
            if len(calls)==1:out={'answer_mode':'facts','detail':'brief','claim_ids':['ilo_exposure_estimate','ilo_adoption_limit','radio_no_automatic_peace']}
            else:
                segment=json.loads(messages[1]['content'])['candidate_segments'][0]
                self.assertEqual(segment['claim_ids'],['ilo_exposure_estimate'])
                out={'verdicts':[{'id':'s1','reason':'Synthetic brief-facts fixture',**{k:True for k in CHECKS}}]}
            return {'response':json.dumps(out),'finish_reason':'stop'}
        result=bot.answer("Leave your politics aside and give only the study's dated finding in two sentences.",generate,state=state)
        self.assertEqual(result['answer_mode'],'facts');self.assertEqual(result['detail'],'brief')
        self.assertEqual([s['stage'] for s in result['stages']],['select','check'])
        self.assertEqual(result['response'].count('.'),2)
        self.assertNotIn('[radio_science]',result['response'])

    def test_mixed_mode_materializes_selected_facts_and_preserves_valid_partial_review(self):
        profile,collection,ledger=build(source_plan=Path('config/ghost_source_plan_v2.json'))
        for complete in (False,True):
            with self.subTest(complete=complete):
                bot=GhostChat(profile,collection,ledger);calls=[]
                def generate(messages):
                    calls.append(messages)
                    if len(calls)==1:
                        out={'answer_mode':'mixed','detail':'normal','claim_ids':['ilo_exposure_estimate','ilo_adoption_limit','ilo_transformation_assessment','radio_social_control']}
                    elif len(calls)==2:
                        data=json.loads(messages[1]['content'])
                        self.assertIn('ilo_transformation_assessment',[c['id'] for c in data['evidence_propositions']])
                        self.assertEqual(data['draft_format'],'plain_prose')
                        return {'response':"I would not wait for 'automatic' progress. [radio_science][ilo_genai_2025]",'finish_reason':'stop'}
                    else:
                        segments=json.loads(messages[1]['content'])['candidate_segments']
                        self.assertEqual(segments[0]['claim_ids'],['ilo_exposure_estimate','ilo_adoption_limit'])
                        self.assertEqual(segments[1]['text'],'I would not wait for *automatic* progress.')
                        reviewed=segments if complete else segments[:1]
                        out={'verdicts':[{'id':s['id'],'reason':'Synthetic mixed-mode fixture',**{k:True for k in CHECKS}} for s in reviewed]}
                    return {'response':json.dumps(out),'finish_reason':'stop'}
                result=bot.answer('How would you separate the ILO findings from your own judgment?',generate)
                self.assertEqual(result['state_after']['accepted_claim_ids'],['ilo_exposure_estimate','ilo_adoption_limit'])
                self.assertTrue(result['application_format_normalizations'])
                if complete:
                    self.assertIn('*automatic*',result['response']);self.assertFalse(result['missing_verdict_ids'])
                else:
                    self.assertEqual(result['status'],'partial');self.assertEqual(result['missing_verdict_ids'],['s2'])
                    self.assertNotIn('*automatic*',result['response']);self.assertFalse(result['state_after']['interpretation_basis_claim_ids'])

    def test_definite_study_reference_retains_context_but_explicit_new_subject_wins(self):
        profile,collection,ledger=build(source_plan=Path('config/ghost_source_plan_v2.json'))
        bot=GhostChat(profile,collection,ledger);state=initial_state(collection,ledger)
        state['active_packet_ids']=['ilo_genai_2025','radio_science']
        question="For a moment, leave your politics aside and give only the study's dated finding and its uncertainty in two sentences."
        trace=bot.retriever.retrieve(question,state)
        self.assertEqual({m['packet']['id'] for m in trace['matches']},{'ilo_genai_2025','radio_science'})
        switched=bot.retriever.retrieve('Change the subject: what does the Blumkin article say about its chronology?',state)
        self.assertEqual([m['packet']['id'] for m in switched['matches']],['blumkin'])



class BriefFormsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile,cls.collection,cls.ledger=build(source_plan=Path('config/ghost_source_plan_v3.json'))
        cls.cards={c['id']:c for c in cls.ledger['claims']}

    def test_brief_scope_retains_method_condition_and_one_sentence_is_real(self):
        for question,sentence_limit in [('Give the dated ILO finding and its implementation limits in two sentences.',2),('Give only the ILO evidence limit in one sentence.',1)]:
            calls=[];bot=GhostChat(self.profile,self.collection,self.ledger)
            def generate(messages):
                calls.append(messages);data=json.loads(messages[1]['content'])
                if len(calls)==1:out={'answer_mode':'facts','detail':'brief','claim_ids':['ilo_exposure_estimate','ilo_adoption_limit','ilo_transformation_assessment']}
                else:out={'verdicts':[{'id':s['id'],'reason':'Synthetic compact-render fixture, not semantic gold',**{k:True for k in CHECKS}} for s in data['candidate_segments']]}
                return {'response':json.dumps(out),'finish_reason':'stop'}
            result=bot.answer(question,generate)
            with self.subTest(sentences=sentence_limit):
                self.assertEqual([s['stage'] for s in result['stages']],['select','check'])
                self.assertIn('20 May 2025',result['response'])
                self.assertIn('not observed job losses',result['response'])
                self.assertEqual(result['response_budget']['displayed_sentences_estimate'],sentence_limit)
                self.assertFalse(result['response_budget']['over_sentence_target'])
                self.assertFalse(result['response_budget']['over_target'])
                if sentence_limit==2:
                    self.assertIn('upper threshold',result['response']);self.assertIn('if GenAI were fully implemented',result['response'])
                    self.assertEqual(result['state_after']['accepted_claim_ids'],['ilo_exposure_estimate','ilo_adoption_limit'])
                else:self.assertEqual(result['state_after']['accepted_claim_ids'],['ilo_exposure_estimate'])
                self.assertNotIn('_fact_form',result['state_after'])

    def test_tampered_brief_forms_or_changed_source_require_new_review(self):
        old=json.loads((ROOT/'evaluation/ghost_chat_v2/claims.json').read_text())
        self.assertEqual(self.collection,json.loads((ROOT/'evaluation/ghost_chat_v2/collection.json').read_text()))
        by_id={c['id']:c for c in old['claims']}
        for c in self.ledger['claims']:
            self.assertTrue(all(c[k]==v for k,v in by_id[c['id']].items()))
        self.assertEqual(sum('brief_statement' in c for c in self.ledger['claims']),4)
        changed=copy.deepcopy(self.ledger);next(c for c in changed['claims'] if c['id']=='ilo_exposure_estimate')['brief_statement']='The study proves actual losses.'
        with self.assertRaises(EvidenceError):GhostChat(self.profile,self.collection,changed)
        collection=copy.deepcopy(self.collection);ledger=copy.deepcopy(self.ledger)
        next(p for p in collection['packets'] if p['id']=='ilo_genai_2025')['blocks'][1]['text']+=' Added context requiring review.'
        collection['packets_sha256']=fingerprint(collection['packets']);ledger['collection_sha256']=collection['packets_sha256']
        with self.assertRaises(EvidenceError):GhostChat(self.profile,collection,ledger)

    def test_model_cannot_rewrite_forms_and_exact_quotes_keep_original_anchors(self):
        selected={'ilo_exposure_estimate':self.cards['ilo_exposure_estimate']}
        segment={'id':'s1','kind':'fact','claim_ids':list(selected),'form':'brief','text':'Invented 2026 measured outcome.'}
        validated=validate_segments({'segments':[segment]},selected)
        self.assertEqual(validated[0]['text'],selected['ilo_exposure_estimate']['brief_statement'])
        text,_,_=render(validated,{'s1'},selected)
        self.assertNotIn('Invented',text)
        with self.assertRaises(EvidenceError):validate_segments({'segments':[{**segment,'form':'unknown'}]},selected)
        quote={'id':'s1','kind':'quote','quote':{'claim_id':'ilo_exposure_estimate','anchor_index':0}}
        validated=validate_segments({'segments':[quote]},selected)
        text,_,_=render(validated,{'s1'},selected)
        self.assertIn(selected['ilo_exposure_estimate']['anchors'][0]['text'],text)
        ids,text,budget=plan_response_budget('Explain the source finding.',selected,{'_answer_mode':'facts','_detail':'normal'})
        self.assertIn(selected['ilo_exposure_estimate']['statement'],text)
        self.assertNotIn('fact_form',budget)


class GhostEvidenceTest(unittest.TestCase):
    def setUp(self):self.bot=load_active()

    def test_original_context_roles_and_certainty_retained_without_inference_or_memory(self):
        state=initial_state(self.bot.collection,self.bot.ledger);state['turns']=3;state['active_packet_ids']=['hearing']
        original=copy.deepcopy(state)
        view=evidence_view(self.bot,packet_ids=['hearing','ilo_genai_2025'],state=state)
        self.assertEqual(state,original);self.assertEqual(view['state_before'],view['state_after'])
        self.assertEqual(view['source_packets'],[next(p for p in self.bot.collection['packets'] if p['id']==pid) for pid in ['hearing','ilo_genai_2025']])
        self.assertEqual(view['model_calls'],0);self.assertIsNone(view['generated_answer']);self.assertFalse(view['semantic_verification'])
        output=render_evidence(view)
        for packet in view['source_packets']:
            for block in packet['blocks']:
                self.assertIn(block['text'],output);self.assertIn(block['speaker'],output)
        self.assertIn('1897, I should have said',output);self.assertIn('potential exposure',output)
        view['source_packets'][0]['blocks'][0]['text']='mutated copy'
        self.assertNotEqual(next(p for p in self.bot.collection['packets'] if p['id']=='hearing')['blocks'][0]['text'],'mutated copy')

    def test_retrieval_candidates_are_not_asserted_to_answer_question(self):
        view=evidence_view(self.bot,'What does Bessedovsky prove about an unnamed informant?')
        self.assertIn('bessedovsky',view['retrieval']['packet_ids'])
        self.assertIn('not a generated answer',view['notice']);self.assertFalse(view['semantic_verification'])
        for ids in [[],['unknown'],['hearing','hearing'],['hearing','eastman','blumkin'],[True]]:
            with self.subTest(ids=ids),self.assertRaises(EvidenceError):evidence_view(self.bot,packet_ids=ids)
        with self.assertRaises(EvidenceError):evidence_view(self.bot)

    def test_literal_source_markup_cannot_close_display_fence(self):
        text='source\n~~~\n<script>untrusted source text</script>\n~~~~~'
        result=literal(text);fence=result.splitlines()[0][:-4]
        self.assertEqual(fence,'~~~~~~');self.assertEqual(result.splitlines()[-1],fence)
        self.assertIn(text,result)

    def test_cli_source_inspection_requires_no_endpoint_and_keeps_json_clean(self):
        out=subprocess.run([sys.executable,'scripts/ghost_chat.py','--evidence-only','--source-id','hearing','--source-format','json'],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(out.returncode,0,out.stderr)
        view=json.loads(out.stdout);self.assertEqual(view['model_calls'],0)
        self.assertEqual([p['id'] for p in view['source_packets']],['hearing'])
        out=subprocess.run([sys.executable,'scripts/ghost_chat.py','--source-id','hearing'],cwd=ROOT,capture_output=True,text=True)
        self.assertNotEqual(out.returncode,0);self.assertIn('requires --evidence-only',out.stderr)


if __name__ == '__main__':
    unittest.main()
