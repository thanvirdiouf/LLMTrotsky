"""Shared packet loading, BM25 retrieval and citation diagnostics."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
MODEL = {"model_id": "Qwen/Qwen3.5-9B", "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a"}
STOP = set("a an the and or of to in on at for from by with is are was were be been being it its this that these those i my me you your we our us he his him she her they their them as do does did have has had what which who whom when where why how would could should can will may might must about all any some only then than so but if not no now please explain tell more detail briefly give say said source sources account article letter evidence".split())


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def terms(text):
    return [w for w in re.findall(r"[^\W_]+", text.casefold()) if len(w) > 2 and w not in STOP]


def load_collection(path):
    value = json.loads(Path(path).read_text())
    packets = value["packets"]
    if not packets or len({p['id'] for p in packets}) != len(packets):
        raise ValueError("Empty collection or duplicate packet IDs")
    if fingerprint(packets) != value['packets_sha256']:
        raise ValueError("Collection integrity mismatch")
    for p in packets:
        if not p['blocks'] or p['composition_date_interval']['latest'] > value['historical_as_of']:
            raise ValueError("Missing context or future composition date")
    return value


class Retriever:
    """BM25 over complete reviewed context packets; never crop away a caveat."""
    def __init__(self, collection):
        self.collection = collection
        self.packets = collection['packets']
        self.counts = [Counter(terms(p['title'] + ' ' + '\n'.join(b['text'] for b in p['blocks']))) for p in self.packets]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = sum(self.lengths) / len(self.lengths)
        self.df = Counter(w for c in self.counts for w in c)

    def retrieve(self, question, history=(), *, top_k=2, max_chars=26000):
        if not isinstance(question, str) or not question.strip() or top_k < 1 or max_chars < 1:
            raise ValueError("Nonempty question and positive retrieval limits required")
        query = Counter(terms(question))
        # Resolve short/anaphoric follow-ups from human turns only. Never index a
        # model's invented answer; substantive topic changes start a new query.
        anaphoric = re.search(r"\b(it|that|this|he|his|they|their|those|you said|more|shorter|longer)\b", question, re.I)
        if len(query) < 5 or anaphoric:
            for m in [m for m in history if m['role'] == 'user'][-2:]:
                for w in set(terms(m['content'])):
                    query[w] += .35
        return self.rank(query, top_k, max_chars)

    def rank(self, query, top_k, max_chars):
        ranked = []
        for p, counts, length in zip(self.packets, self.counts, self.lengths):
            matched = sorted(set(query) & set(counts))
            score = 0.
            for w in matched:
                tf = counts[w]
                idf = math.log(1 + (len(self.packets) - self.df[w] + .5) / (self.df[w] + .5))
                score += query[w] * idf * tf * 2.2 / (tf + 1.2 * (.25 + .75 * length / self.average))
            if score >= 1.0:
                ranked.append((score, p['id'], matched, p))
        ranked.sort(key=lambda x: (-x[0], x[1]))
        selected, omitted, used = [], [], 0
        for score, pid, matched, packet in ranked[:top_k]:
            size = len(json.dumps(packet, ensure_ascii=False))
            if used + size > max_chars:
                omitted.append(pid)
                continue
            selected.append({'packet': packet, 'score': round(score, 6), 'matched_terms': matched})
            used += size
        return {'query_terms': dict(sorted(query.items())), 'method': 'bm25_complete_context_v1',
                'matches': selected, 'budget_omitted': omitted, 'top_k': top_k,
                'status': 'candidates_require_interpretation' if selected else 'insufficient_evidence',
                'collection_sha256': self.collection['packets_sha256']}


def response_diagnostics(text, trace):
    """Mechanical citation checks only; citation presence is not entailment."""
    cited = set(re.findall(r'\[([a-z][a-z0-9_-]*)\]', text))
    allowed = {m['packet']['id'] for m in trace['matches']}
    return {'cited_packet_ids': sorted(cited), 'unknown_citation_ids': sorted(cited - allowed),
            'no_citations_with_evidence': bool(allowed) and not cited,
            'semantic_correctness': 'requires_source_review'}
