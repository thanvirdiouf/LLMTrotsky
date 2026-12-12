"""Evidence-first base chatbot with explicit topic state and checked rendering.

Semantic review is a fallible model judgment. Structural checks enforce source
membership, immutable claim metadata, exact quotation spans and citation IDs.
"""
from copy import deepcopy
import json
import re

try:
    from .grounded_chat import Retriever, fingerprint
except ImportError:
    from grounded_chat import Retriever, fingerprint

REFUSAL = "I cannot establish that from this source collection."
REVIEW_FAILURE = "I cannot give a sufficiently supported answer from these sources."
STATUSES = {'documented_statement', 'reported_allegation', 'prediction', 'inference', 'hypothesis', 'explicit_limit'}
CHECKS = ('supported', 'certainty_preserved', 'attribution_preserved', 'temporal_safe', 'relevant', 'no_extra_claims')


class EvidenceError(ValueError):
    pass


def parse_object(text):
    """Strict JSON, no code execution, duplicate keys, NaNs or partial repair."""
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise EvidenceError('Duplicate JSON field')
            result[key] = value
        return result
    def invalid(_):
        raise EvidenceError('Nonfinite JSON constant')
    try:
        value = json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)
    except (ValueError, TypeError) as exc:
        raise EvidenceError('Expected one complete JSON object') from exc
    if not isinstance(value, dict):
        raise EvidenceError('Expected a JSON object')
    return value


def validate_ledger(collection, ledger):
    if ledger['collection_sha256'] != collection['packets_sha256']:
        raise EvidenceError('Claim ledger belongs to a different collection')
    packets = {p['id']: p for p in collection['packets']}
    seen = set()
    for claim in ledger['claims']:
        if (claim['id'] in seen or claim['packet_id'] not in packets or claim['status'] not in STATUSES
                or not claim['statement'].strip() or not claim['attribution'].strip() or not claim['anchors']):
            raise EvidenceError('Invalid/duplicate evidence proposition')
        seen.add(claim['id'])
        packet = packets[claim['packet_id']]
        if claim['composition_date_interval'] != packet['composition_date_interval']:
            raise EvidenceError('Claim date differs from its original source')
        blocks = {b['block_id']: b for b in packet['blocks']}
        for anchor in claim['anchors']:
            block = blocks.get(anchor['block_id'])
            if not block or not anchor['text'] or anchor['text'] not in block['text'] or anchor['speaker'] != block['speaker']:
                raise EvidenceError('Claim anchor/text/speaker differs from source')
    if set(ledger['topic_aliases']) != set(packets):
        raise EvidenceError('Topic aliases must cover exactly the bounded collection')
    return ledger


def initial_state(collection, ledger):
    return {'schema_version': 2, 'collection_sha256': collection['packets_sha256'],
            'ledger_sha256': fingerprint(ledger), 'active_packet_ids': [],
            'accepted_claim_ids': [], 'turns': 0}


class SourceStateRetriever:
    def __init__(self, collection, ledger):
        self.collection = collection
        self.ledger = validate_ledger(collection, ledger)
        self.base = Retriever(collection)
        self.packets = {p['id']: p for p in collection['packets']}

    def retrieve(self, question, state, *, top_k=2, max_chars=26000):
        if (state.get('collection_sha256') != self.collection['packets_sha256']
                or state.get('ledger_sha256') != fingerprint(self.ledger)
                or not set(state.get('active_packet_ids', [])) <= self.packets.keys()
                or not set(state.get('accepted_claim_ids', [])) <= {c['id'] for c in self.ledger['claims']}):
            raise EvidenceError('Conversation state is stale or contains unknown evidence')
        if not isinstance(question, str) or not question.strip() or top_k < 1 or max_chars < 1:
            raise EvidenceError('Question and positive retrieval limits required')
        explicit = [pid for pid, aliases in self.ledger['topic_aliases'].items()
                    if any(re.search(r'(?<!\w)'+re.escape(alias)+r'(?!\w)', question, re.I) for alias in aliases)]
        reset = bool(re.search(r'\b(change (?:the )?subject|switch|new topic|instead|another question)\b', question, re.I))
        # An explicit subject wins even if the request also contains "that".
        # Unknown substantive questions do not inherit a source merely because
        # they follow a sourced reply. Ambiguous short follow-ups can retain it.
        followup = bool(re.search(r'\b(that|this|it|he|his|they|their|more|shorter|longer|you said|previous|still|why|those)\b', question, re.I))
        retained = state['active_packet_ids'] if followup and not reset and not explicit else []
        anchors = explicit or retained
        lexical = self.base.retrieve(question, (), top_k=max(top_k, len(self.packets)), max_chars=1000000)
        ranked = {m['packet']['id']: m for m in lexical['matches']}
        order = list(dict.fromkeys(anchors + [m['packet']['id'] for m in lexical['matches']]))
        matches, omitted, used = [], [], 0
        for pid in order[:top_k]:
            size = len(json.dumps(self.packets[pid], ensure_ascii=False))
            if used + size > max_chars:
                omitted.append(pid)
                continue
            item = deepcopy(ranked.get(pid, {'packet': self.packets[pid], 'score': None, 'matched_terms': []}))
            item['selection_reason'] = 'explicit_topic' if pid in explicit else 'retained_topic' if pid in retained else 'lexical_candidate'
            matches.append(item); used += size
        selected = {m['packet']['id'] for m in matches}
        active = [pid for pid in anchors if pid in selected]
        # Lexical candidates alone do not become durable topic authority.
        trace = {**lexical, 'method': 'explicit_source_state_v2', 'matches': matches,
                 'budget_omitted': omitted, 'top_k': top_k, 'explicit_packet_ids': explicit,
                 'retained_packet_ids': retained, 'active_packet_ids': active,
                 'topic_reset': reset, 'historical_as_of': self.collection['historical_as_of'],
                 'status': 'candidates_require_interpretation' if matches else 'insufficient_evidence'}
        return trace


def claims_for_trace(ledger, trace):
    ids = {m['packet']['id'] for m in trace['matches']}
    return {c['id']: deepcopy(c) for c in ledger['claims'] if c['packet_id'] in ids}


def validate_plan(plan, available):
    if set(plan) != {'claim_ids', 'answerable'} or type(plan['answerable']) is not bool or not isinstance(plan['claim_ids'], list):
        raise EvidenceError('Invalid evidence-selection schema')
    ids = plan['claim_ids']
    if (any(not isinstance(cid, str) for cid in ids) or len(ids) != len(set(ids))
            or len(ids) > 8 or set(ids) - available.keys() or plan['answerable'] != bool(ids)):
        raise EvidenceError('Unknown/duplicate/unsupported claim selection')
    return [available[cid] for cid in ids]


def validate_draft(draft, selected, *, max_segments=6):
    if set(draft) != {'segments'} or not isinstance(draft['segments'], list) or not 1 <= len(draft['segments']) <= max_segments:
        raise EvidenceError('Invalid answer segment count')
    seen = set()
    for segment in draft['segments']:
        if not isinstance(segment, dict) or set(segment) not in ({'id', 'text', 'claim_ids'}, {'id', 'quote'}):
            raise EvidenceError('Invalid answer segment schema')
        if not isinstance(segment['id'], str) or not re.fullmatch(r's[1-6]', segment['id']) or segment['id'] in seen:
            raise EvidenceError('Invalid/duplicate answer segment ID')
        seen.add(segment['id'])
        if 'quote' in segment:
            quote = segment['quote']
            if not isinstance(quote, dict) or set(quote) != {'claim_id', 'anchor_index'}:
                raise EvidenceError('Quotes must reference immutable source anchors')
            cid, index = quote['claim_id'], quote['anchor_index']
            if not isinstance(cid, str) or cid not in selected or type(index) is not int or not 0 <= index < len(selected[cid]['anchors']):
                raise EvidenceError('Unknown quote anchor')
        else:
            text, ids = segment['text'], segment['claim_ids']
            if (not isinstance(text, str) or not text.strip() or len(text) > 1600
                    or re.search(r'["“”«»「」『』＂`\[\]<>\n\r]|(?<!\w)\x27[^\x27\n]+\x27(?!\w)|‘[^’]+’', text)
                    or not isinstance(ids, list) or not ids or any(not isinstance(cid, str) for cid in ids)
                    or len(ids) != len(set(ids)) or set(ids) - selected.keys()):
                raise EvidenceError('Prose cannot supply raw citations/quotes or unknown claims')
    return draft['segments']


def validate_review(review, segments):
    if set(review) != {'verdicts'} or not isinstance(review['verdicts'], list):
        raise EvidenceError('Invalid support-check schema')
    verdicts = review['verdicts']
    ids = [s['id'] for s in segments]
    if any(not isinstance(v, dict) for v in verdicts) or [v.get('id') for v in verdicts] != ids:
        raise EvidenceError('Support review must cover every segment once in order')
    for verdict in verdicts:
        if (set(verdict) != {'id', 'reason', *CHECKS} or not isinstance(verdict['reason'], str)
                or not verdict['reason'].strip() or any(type(verdict[k]) is not bool for k in CHECKS)):
            raise EvidenceError('Invalid support verdict')
    return {v['id'] for v in verdicts if all(v[k] for k in CHECKS)}


def segment_claim_ids(segment):
    return [segment['quote']['claim_id']] if 'quote' in segment else segment['claim_ids']


def render_segments(segments, accepted, selected):
    rendered, used = [], []
    for segment in segments:
        if segment['id'] not in accepted:
            continue
        ids = segment_claim_ids(segment)
        citations = list(dict.fromkeys(selected[cid]['packet_id'] for cid in ids))
        if 'quote' in segment:
            quote = segment['quote']; claim = selected[quote['claim_id']]
            anchor = claim['anchors'][quote['anchor_index']]
            # The bytes quoted come exclusively from a validated source anchor.
            text = f'The source records {anchor["speaker"]}: “{anchor["text"]}”'
        else:
            text = segment['text'].strip()
        rendered.append(text+' '+''.join('['+pid+']' for pid in citations))
        used.extend(ids)
    return '\n\n'.join(rendered), list(dict.fromkeys(used))
