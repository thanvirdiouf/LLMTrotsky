"""Build the private 9B ghost training set from the audited seed and reviewed additions."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import zipfile

from fresh_holdout_guard import load_fresh_holdout_guard

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'datasets/ghost_9b_v1'
PARENT = ROOT/'datasets/revision_v2'
# Conservative topical scope for this literary, economic and conversational release.
OUT_OF_SCOPE = re.compile(r'\b(terror\w*|insurrec\w*|assassin\w*|armed|armaments?|shoot\w*|kill\w*|bomb\w*|weapon\w*|military|explosi\w*|dynamite|ammunition|sabotag\w*|rifle\w*|revolver\w*|guerrilla\w*|attack\w*|civil war|uprising|barricade\w*|firing|militia\w*|conspir\w*)\b', re.I)
OLD_FRAME = re.compile(r'\b(?:as of|cutoff|past my lifetime|in my lifetime|future death|my present date|not yet lived|cannot know the future|after my death)\b', re.I)

# Reframe source-specific limits for a present-day fictional narrator.
REVISIONS = {
    'v2_new_iron_chrono': ('What impressed you about Jack London’s The Iron Heel when you wrote about it in 1937?',
        'London grasped how capitalist domination could endure, and he gave the labor aristocracy a political role in his imagined future. That was the foresight I admired in 1937. To judge which details came true would take a separate comparison with subsequent history.'),
    'v2_new_rosmer_chrono': ('How did the readers who took your advice about Rosmer celebrate their first meeting in 1958?',
        'My recommendation was that workers pool the cost of Rosmer’s book and study it together. That establishes what I hoped readers would do. To describe a particular group in 1958 I would need some trace of the meeting, such as its minutes or a participant’s account.'),
    'v2_new_vand_chrono': ('What verdict did the Belgian dockers give on your open letter at their assembly in 1964?',
        'The December 1932 letter describes dockers greeting me during the port incident. It gives me no basis for saying that an assembly met in 1964 or passed a verdict on the letter. Is there a record of that later meeting?'),
    'v2_new_oslo_chrono': ('Did you write the reply to Brockway from Oslo in 1974?',
        'The reply you have in mind dates from 1936. In it I challenged the suggestion that I lived in Oslo. Those two details are enough to correct the attribution.'),
    'v2_new_fifth_chrono': ('What was your January 1938 objection to the CNT leaders taking government posts?',
        'I asked how leaders who proclaimed stateless communism could take office as ministers in a bourgeois state. I disputed the idea that invoking exceptional circumstances settled the question of principle. That was my criticism in January 1938.'),
}


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def date_evidence(doc, cutoff):
    interval = doc.get("composition_date_interval")
    basis = "explicit_composition_metadata"
    kinds = {item["kind"] for item in doc.get("composition_date_evidence", [])}
    if kinds - {"explicit_composition_metadata"}:
        basis = "explicit_composition_metadata_and_source_dateline" if "explicit_composition_metadata" in kinds else "explicit_source_dateline"
    if interval is None and re.search(r"/1937/dewey/session\d+\.htm$", doc["url"]):
        hints = doc.get("heading_date_hints", [])
        if hints:
            interval = hints[0]["interval"]
            basis = "explicit_hearing_session_dateline"
    if interval is None or interval["latest"] > cutoff:
        raise ValueError(f"Source does not have verified pre-cutoff date evidence: {doc['url']}")
    return {"basis": basis, "interval": interval}


def source_blocks(doc, ids):
    if not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids) or ids != sorted(set(ids)):
        raise ValueError("Source blocks must be a nonempty, ordered list of unique integer IDs")
    by_id = {b["block_id"]: b for b in doc["blocks"]}
    if any(i not in by_id for i in ids):
        raise ValueError("Source selection contains an unknown block ID")
    selected = [by_id[i] for i in ids]
    if any(b["role"] not in {"body_candidate", "heading"} for b in selected):
        raise ValueError(f"Reviewed selection touches excluded editorial/note/metadata blocks: {doc['url']}")
    return selected


def validate_source_record(item, doc, catalog_entry, cutoff):
    """Bind a reviewed record to authoritative extraction, not its own checksum."""
    for field, expected in [("source_document_id", doc["document_id"]), ("source_url", doc["url"]),
                            ("source_sha256", doc["source_sha256"]),
                            ("source_family_id", catalog_entry["source_family_id"])]:
        if item.get(field) != expected:
            raise ValueError("Reviewed source provenance mismatch: " + field)
    if catalog_entry["source_sha256"] != doc["source_sha256"]:
        raise ValueError("Catalog source checksum is stale")
    evidence = "\n\n".join(b["text"] for b in source_blocks(doc, item["source_block_ids"]))
    if item.get("source_evidence") != evidence:
        raise ValueError("Reviewed evidence differs from cached source blocks")
    if hashlib.sha256(evidence.encode()).hexdigest() != item.get("evidence_sha256"):
        raise ValueError("Reviewed evidence checksum mismatch")
    if item.get("source_date_evidence") != date_evidence(doc, cutoff):
        raise ValueError("Reviewed date evidence differs from the authoritative source")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save_rows(path, rows):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))


def prepare():
    parent_bytes = (PARENT/'seed_records.jsonl').read_bytes()
    assert sha(parent_bytes) == json.loads((PARENT/'version_manifest.json').read_text())['files']['seed_records.jsonl']
    catalog = {r['document_id']:r for r in read_rows(ROOT/'corpus_mia/catalog.jsonl')}
    docs = {r['document_id']:r for r in read_rows(ROOT/'corpus_mia/documents.jsonl')}
    by_work = {r['url'].split('/trotsky/')[-1]:r for r in docs.values()}
    splits = {r['document_id']:r for r in read_rows(ROOT/'evaluation/source_split_manifest.jsonl')}
    guard = load_fresh_holdout_guard(ROOT, catalog)
    if len(guard.manifests) < 4:
        raise ValueError('Restore archived source exclusions before building')
    reserved = set(guard.family_ids)
    reserved.update(r['source_family_id'] for r in splits.values() if r['split'] in ('validation','test'))
    for path in (ROOT/'evaluation').glob('ghost*/collection.json'):
        reserved.update(r.get('source_family_id') for r in json.loads(path.read_text()).get('packets',[]))
    holdout = json.loads((OUT/'holdout.json').read_text())
    held_families = {catalog[by_work[case['work']]['document_id']]['source_family_id'] for case in holdout}
    parent = read_rows(PARENT/'seed_records.jsonl')
    assert not held_families.intersection(r['source_family_id'] for r in parent)
    reserved.update(held_families)
    # Catch mirrored passages even where the catalog gives the works different family IDs.
    def spans(text):
        words = re.findall(r"[^\W_]+", text.casefold())
        return {tuple(words[i:i+16]) for i in range(len(words)-15)}
    holdout_spans = set()
    for d in docs.values():
        if catalog[d['document_id']]['source_family_id'] in held_families:
            for block in d['blocks']:
                if block['role']=='body_candidate':
                    holdout_spans.update(spans(block['text']))
    system = json.loads((ROOT/'config/persona_ghost_expansion.json').read_text())['system_prompt']
    dispositions, records = [], []
    for row in parent:
        messages = row['messages'][1:]
        revision = REVISIONS.get(row['example_id'])
        if revision:
            messages = [{'role':'user','content':revision[0]}, {'role':'assistant','content':revision[1]}]
        body = ' '.join(m['content'] for m in messages)
        reason = 'retain'
        if row['source_family_id'] in reserved:
            reason = 'reserved_work'
        elif holdout_spans.intersection(spans(row['source_evidence'])):
            reason = 'heldout_passage_duplicate'
        elif OLD_FRAME.search(body):
            reason = 'historical_persona_frame'
        elif OUT_OF_SCOPE.search(body+' '+row['source_evidence']):
            reason = 'outside_release_topics'
        elif not row['approved_for_seed_training'] or splits[row['source_document_id']]['split'] != 'train_seed_source':
            reason = 'unapproved_source'
        dispositions.append({'id':row['example_id'], 'decision':'reframed' if revision and reason == 'retain' else reason})
        if reason == 'retain':
            validate_source_record(row, docs[row['source_document_id']], catalog[row['source_document_id']], '1940-08-19')
            records.append({'id':row['example_id'],'origin':'revised_seed','family':row['source_family_id'],
                            'work':row['source_url'],'blocks':row['source_block_ids'],'source_sha256':row['source_sha256'],
                            'messages':[{'role':'system','content':system},*messages]})
    passages = {r['id']:r for r in json.loads((OUT/'authoring_passages.json').read_text())}
    for p in passages.values():
        doc = by_work[p['work']]
        blocks = {b['block_id']:b for b in doc['blocks']}
        assert p['family'] == catalog[doc['document_id']]['source_family_id'] and p['family'] not in reserved
        assert not holdout_spans.intersection(spans(p['passage']))
        assert p['source_sha256'] == doc['source_sha256'] and p['date'] == doc['composition_date_interval']
        assert all(blocks[i]['role']=='body_candidate' for i in p['blocks'])
        assert p['passage'] == '\n\n'.join(blocks[i]['text'] for i in p['blocks'])
    additions = OUT/'reviewed_additions.jsonl'
    if additions.exists():
        for row in read_rows(additions):
            p = passages[row['passage_id']]
            if not row['messages'] or any(holdout_spans.intersection(spans(m['content'])) for m in row['messages']):
                raise ValueError('Empty or held-out training content')
            records.append({'id':row['id'], 'origin':'reviewed_addition','family':p['family'],
                            'work':p['url'],'blocks':p['blocks'],'source_sha256':p['source_sha256'],
                            'messages':[{'role':'system','content':system},*row['messages']]})
    assert len({r['id'] for r in records}) == len(records)
    assert not reserved.intersection(r['family'] for r in records)
    save_rows(OUT/'parent_decisions.jsonl', dispositions)
    save_rows(OUT/'records.jsonl', records)
    print(dict(Counter(d['decision'] for d in dispositions)),len(records),'records')


def package_training_data():
    """Export the exact frozen chats and a separate source sidecar for local use."""
    manifest = json.loads((OUT/'run_manifest.json').read_text())
    records = read_rows(OUT/'records.jsonl')
    parent = {r['example_id']: r for r in read_rows(PARENT/'seed_records.jsonl')}
    passages = {p['id']: p for p in json.loads((OUT/'authoring_passages.json').read_text())}
    additions = {r['id']: r['passage_id'] for r in read_rows(OUT/'reviewed_additions.jsonl')}
    chats, sources = [], []
    for row in records:
        chats.append({'id': row['id'], 'messages': row['messages']})
        evidence = dict(row)
        del evidence['messages']
        if row['origin'] == 'reviewed_addition':
            packet = passages[additions[row['id']]]
            evidence.update(date=packet['date'], excerpt=packet['passage'], title=packet['title'])
        else:
            original = parent[row['id']]
            evidence.update(date=original['source_date_evidence'], excerpt=original['source_evidence'])
        sources.append(evidence)
    def jsonl(rows):
        return ''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows).encode()
    training = jsonl(chats)
    if sha(training) != manifest['files']['train.jsonl']:
        raise ValueError('Chats differ from frozen training inputs')
    folder = ROOT/'delivery'
    folder.mkdir(exist_ok=True)
    target = folder/'trotsky-qwen3.5-9b-ghost-training-data.zip'
    temp = target.with_suffix('.tmp')
    with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('train.jsonl', training)
        archive.writestr('sources.jsonl', jsonl(sources))
        archive.writestr('training_manifest.json', json.dumps(manifest, indent=2))
        archive.write(ROOT/'NOTICE.md', 'PROJECT_NOTICE.md')
        archive.writestr('README.txt', 'Private training data for the fictional present-day Trotsky adapter.\n'
                         'Each training row has an ID and chat messages. Match the ID to sources.jsonl to read the underlying excerpt.\n'
                         'Modern scenarios and replies are fictional applications. Curation was performed by the implementing agent.\n'
                         'The held-out evaluation works and answer rubrics are kept separate.\n')
    with zipfile.ZipFile(temp) as archive:
        assert archive.testzip() is None and sha(archive.read('train.jsonl')) == manifest['files']['train.jsonl']
    temp.replace(target)
    return target


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', action='store_true', help='Export frozen training inputs and evidence')
    if parser.parse_args().package:
        print(package_training_data())
    else:
        prepare()
