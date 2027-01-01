"""Check a private dialogue batch and export only the reviewed revision.

Run from the project root with the local tokenizer environment. Each section
in dialogues.txt starts with '## id|category|work|blocks|source note'.
Start alternating messages with 'U> ' and 'A> ' at the beginning of a line.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys

from adapter_workflow import artifact, digest, encode, fingerprint, immutable, read, rows
import depth_training
from evaluate_ghost_source_pair import ADAPTER
from fresh_holdout_guard import load_fresh_holdout_guard
from prepare_ghost_adapter_data import OLD_FRAME, OUT_OF_SCOPE, source_blocks

CATEGORIES = {'history', 'modern', 'debate', 'sustained', 'personal', 'humour', 'correction', 'ordinary'}


def parse(text, persona):
    sections = re.split(r'^## ', text, flags=re.M)
    if sections.pop(0).strip() or not sections:
        raise ValueError('Expected dialogue sections')
    for section in sections:
        header, body = section.split('\n', 1)
        key, category, work, blocks, note = header.split('|')
        if not re.fullmatch('[a-z][a-z0-9_]*', key) or category not in CATEGORIES or not note.strip():
            raise ValueError(header)
        parts = re.split(r'^([UA])> ', body, flags=re.M)
        if parts.pop(0).strip() or len(parts) < 4 or len(parts) % 4:
            raise ValueError(f'Incomplete dialogue {key}')
        messages = [dict(role='system', content=persona)]
        for who, value in zip(parts[::2], parts[1::2], strict=True):
            value = value.strip()
            if who != ('U' if len(messages) % 2 else 'A') or not value or re.search(r'<\||</?think>', value, re.I):
                raise ValueError(f'Invalid turn in {key}')
            if OLD_FRAME.search(value) or OUT_OF_SCOPE.search(value):
                raise ValueError(f'Check topic or historical framing in {key}')
            messages.append(dict(role='user' if who == 'U' else 'assistant', content=value))
        yield dict(id=key, category=category, work=work, blocks=list(map(int, blocks.split(','))),
                   note=note, messages=messages)


def reserved_families(catalog, guard):
    splits = rows(Path('evaluation/source_split_manifest.jsonl'))
    if len(guard.manifests) < 7 or {r['document_id'] for r in splits} != set(catalog):
        raise ValueError('Restore source exclusions and split manifest')
    reserved = set(guard.family_ids)
    for row in splits:
        if row['source_family_id'] != catalog[row['document_id']]['source_family_id']:
            raise ValueError('Stale source split')
        if row['split'] not in ('train_seed_source', 'unassigned_pending_review'):
            reserved.add(row['source_family_id'])
    by_work = {r['url'].split('/trotsky/')[-1]: r['source_family_id'] for r in catalog.values()}
    for item in read(Path('datasets/ghost_9b_v1/holdout.json')):
        reserved.add(by_work[item['work']])
    for path in Path('evaluation').glob('ghost*/collection.json'):
        reserved.update(r['source_family_id'] for r in read(path).get('packets', []) if r.get('source_family_id'))
    return reserved


def grams(text):
    words = re.findall(r'[^\W_]+', text.casefold())
    return zip(*(words[i:] for i in range(12)))


def check_overlap(records, sources, batch, catalog, reserved):
    seen, fragments = set(), set()
    for record in records:
        for m in record['messages'][1:]:
            value = m['content'].casefold()
            if value in seen or not fragments.isdisjoint(grams(value)):
                raise ValueError('Repeated wording in ' + record['id'])
            seen.add(value)
            fragments.update(grams(value))
    ids = {r['id'] for r in records}
    for path in Path('datasets').glob('ghost_9b_*/records.jsonl'):
        if path.parent != batch:
            for r in rows(path):
                if r['id'] in ids:
                    raise ValueError('Reused dialogue ID ' + r['id'])
                for m in r['messages'][1:]:
                    if m['content'].casefold() in seen or not fragments.isdisjoint(grams(m['content'])):
                        raise ValueError(f'Prior dialogue overlap in {path} with {r["id"]}')
    for path in Path('evaluation').glob('ghost_9b_*/rubric.json'):
        for case in read(path).get('cases', []):
            history = [m['content'] for m in case.get('history', [])]
            for text in [*case.get('questions', []), *history]:
                if text.casefold() in seen or not fragments.isdisjoint(grams(text)):
                    raise ValueError(f'Development question or history overlap in {path}')
    for source in sources:
        fragments.update(grams(source['passage']))
    with Path('corpus_mia/documents.jsonl').open() as stream:
        for line in stream:
            doc = json.loads(line)
            if catalog[doc['document_id']]['source_family_id'] in reserved:
                if not fragments.isdisjoint(grams(' '.join(b['text'] for b in doc['blocks']))):
                    raise ValueError('Twelve-word match to a reserved work')


def bind(drafts):
    catalog = {r['document_id']: r for r in rows(Path('corpus_mia/catalog.jsonl'))}
    guard = load_fresh_holdout_guard(Path.cwd(), catalog)
    reserved = reserved_families(catalog, guard)
    works = {r['work'] for r in drafts}
    docs = {}
    with Path('corpus_mia/documents.jsonl').open() as stream:
        for line in stream:
            doc = json.loads(line)
            work = doc['url'].split('/trotsky/')[-1]
            if work in works:
                if work in docs:
                    raise ValueError('Ambiguous work ' + work)
                docs[work] = doc
    records, sources = [], []
    for row in drafts:
        doc = docs[row['work']]
        c = catalog[doc['document_id']]
        family = c['source_family_id']
        guard.check_source(doc['document_id'], family)
        if family in reserved or c['page_kind'] != 'text_candidate' or c['persona_cutoff_status'] != 'on_or_before_cutoff':
            raise ValueError('Reserved or undated work ' + row['work'])
        if any(c[k] != doc[k] for k in ('source_sha256', 'url', 'composition_date_interval')):
            raise ValueError('Stale catalog entry')
        body = re.sub(r'\s+', ' ', doc['body_candidate_text']).strip()
        if hashlib.sha256(body.encode()).hexdigest() != doc['body_candidate_sha256']:
            raise ValueError('Source body checksum mismatch')
        blocks = source_blocks(doc, row['blocks'])
        passage = '\n\n'.join(b['text'] for b in blocks)
        if any(b['role'] != 'body_candidate' for b in blocks) or OUT_OF_SCOPE.search(passage):
            raise ValueError('Check source for ' + row['id'])
        provenance = dict(family=family, work=row['work'], blocks=row['blocks'], source_sha256=c['source_sha256'])
        records.append(dict(id=row['id'], origin='agent_authored_dialogue', category=row['category'],
                            messages=row['messages'], **provenance))
        sources.append(dict(dialogue_id=row['id'], document_id=doc['document_id'], url=c['url'],
                            title=c['title'], date=c['composition_date_interval'], note=row['note'],
                            passage=passage, **provenance))
    return records, sources, catalog, reserved, guard.manifests


def require_review(review, hashes):
    if (review.get('items') != hashes or not str(review.get('reviewer') or '').strip() or
            set(review.get('checks', {})) != set(hashes) or
            not all(isinstance(note, str) and note.strip() for note in review['checks'].values())):
        raise ValueError('Review every dialogue against the exact source and draft before export')


def preview(records, sources):
    parts = ['# Conversations with a fictional Trotsky',
             'Original training examples written and reviewed by the implementing agent. '
             'The dialogue is fictional. Source notes follow each conversation.']
    for i, (record, source) in enumerate(zip(records, sources, strict=True), 1):
        parts.append(f"## {i}. {record['id'].replace('_', ' ').capitalize()} ({record['category']})")
        for message in record['messages'][1:]:
            speaker = 'Reader' if message['role'] == 'user' else 'Trotsky'
            parts.append(f"**{speaker}**  \n{message['content']}")
        blocks = ', '.join(map(str, source['blocks']))
        parts.append(f"[{source['title']}]({source['url']}), blocks {blocks}. {source['note']}")
    return ('\n\n'.join(parts)+'\n').encode()


def reply_depth(records):
    """Count actual replies at each position, including brief requests."""
    by_turn = {}
    for record in records:
        for turn, message in enumerate(record['messages'][2::2], 1):
            by_turn.setdefault(turn, []).append(len(message['content'].split()))
    return [dict(turn=i, replies=len(words), median=median(words),
                 at_least_200=sum(n >= 200 for n in words)) for i, words in by_turn.items()]


def build(batch, export):
    from transformers import AutoTokenizer
    sys.path.insert(0, 'training/ghost_9b_v1')
    from training_masks import encode_assistant_example
    persona = read(Path('config/persona_ghost_expansion.json'))['system_prompt']
    drafts = list(parse((batch/'dialogues.txt').read_text(), persona))
    records, sources, catalog, reserved, guards = bind(drafts)
    check_overlap(records, sources, batch, catalog, reserved)
    adapter = artifact('expanded')/'adapter'
    if digest(adapter/'adapter_model.safetensors') != ADAPTER:
        raise ValueError('Unexpected reference')
    tok = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
    turns = depth_training.prepare(tok, records, encode_assistant_example)
    training_plan = depth_training.plan(turns)
    words = [len(m['content'].split()) for r in records for m in r['messages'][2::2]]
    stats = dict(categories=Counter(r['category'] for r in records), families=len({s['family'] for s in sources}),
                 works=len({s['work'] for s in sources}), dialogues=len(records), replies=len(words),
                 median=median(words), at_most_60=sum(w <= 60 for w in words), max_words=max(words),
                 turns=Counter(len(t) for _, t in turns), targets=sum(len(t) for _, ts in turns for _, t in ts),
                 max_target=max(len(t) for _, ts in turns for _, t in ts),
                 max_tokens=max(encode_assistant_example(tok, r['messages'], depth_training.CONTEXT)['token_count']
                                for r in records))
    profile = dict(context=depth_training.CONTEXT, by_turn=reply_depth(records))
    print(json.dumps({**stats, **profile}))
    if depth_training.CONTEXT != 1536:
        stats.update(profile)  # Preserve the two original 1536-token manifests byte for byte.
    hashes = {r['id']: fingerprint([r, s]) for r, s in zip(records, sources, strict=True)}
    if not export:
        print(json.dumps(hashes))
        return
    review = batch/'SOURCE_REVIEW.json'
    require_review(read(review), hashes)
    data = [dict(id=r['id'], messages=r['messages']) for r in records]
    files = {name+'.jsonl': b''.join(encode(r)+b'\n' for r in items)
             for name, items in [('records', records), ('sources', sources), ('train', data)]}
    files['plan.json'] = encode(training_plan)
    for name, payload in files.items():
        immutable(batch/name, payload)
    version = batch.name.rsplit('_', 1)[-1]
    immutable(Path('delivery')/f'trotsky-9b-corpus-dialogues-{version}.md', preview(records, sources))
    paths = [batch/n for n in files] + [review, batch/'dialogues.txt', *map(Path, guards)]
    immutable(batch/'manifest.json', encode(dict(stats=stats, persona=fingerprint(persona),
                                                 files={str(f): digest(f) for f in paths})))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('version', type=int)
    parser.add_argument('--export', action='store_true')
    parser.add_argument('--context', type=int, choices=(1536, 2560), default=1536,
                        help='Full transcript token budget for this offline check only')
    args = parser.parse_args()
    # Only the command-line process changes the limit in the frozen training helper.
    depth_training.CONTEXT = args.context
    build(Path('datasets')/f'ghost_9b_corpus_v{args.version}', args.export)
