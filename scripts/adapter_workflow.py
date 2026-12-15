"""Prepare short private adapter comparisons and collect a verified changed-answer report."""
import argparse
import base64
import hashlib
import html
import json
import os
import re
from statistics import median
import subprocess
import tempfile
from pathlib import Path

from evaluate_ghost_source_pair import ADAPTER, BASE, REV, verify
from train_ghost_adapter import digest

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT/'evaluation/adapter_dev_v1'
BENCH_SHA = '9faf03c51cf354759538d2edd8b1157ac684358aa9fadbe0e6b010ba2b41bb52'
DEFAULT_SUFFIX = ('When a question contains a mistaken premise, correct it briefly, '
                  'then answer the part the evidence supports.')
TEMPLATE = ROOT/'training/kaggle_cli/ghost_9b_source_pair_v1'
MODULES = ('evaluate_ghost_source_pair.py', 'train_ghost_adapter.py', 'kbit_preparation.py')
MODEL_FILES = ('adapter_config.json', 'adapter_model.safetensors', 'tokenizer_config.json',
               'tokenizer.json', 'chat_template.jinja')
OWNER = 'thanvirdiouf'
MODELS = {
    'sustained': ('ghost_9b_sustained_v1', 'ghost_sustained', 'trotsky-9b-sustained-adapter/1'),
    'expanded': ('ghost_9b_expanded_v1', 'ghost_9b_result', 'trotsky-9b-expanded-adapter/1'),
    'targeted': ('ghost_9b_targeted_v1', 'ghost_targeted', 'trotsky-9b-targeted-adapter/1'),
}


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()


def fingerprint(value):
    return hashlib.sha256(encode(value)).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def immutable(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        tmp = Path(temp.name)
        temp.write(content)
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise ValueError(f'Frozen file differs: {path}')
    finally:
        tmp.unlink()


def batches(cases):
    # Five turns per arm leaves room for both variants within one ten-reply run.
    result, batch, turns = [], [], 0
    for case in cases:
        count = len(case['questions'])
        if not 1 <= count <= 5 or count != len(case['points']):
            raise ValueError(f'Invalid conversation: {case["id"]}')
        if turns + count > 5:
            result.append(batch)
            batch, turns = [], 0
        batch.append(case)
        turns += count
    return result + ([batch] if batch else [])


def bench():
    path = DEV/'benchmark.json'
    if digest(path) != BENCH_SHA:
        raise ValueError('The frozen development benchmark has changed')
    return read(path)


def artifact(name):
    local, subdir, _ = MODELS[name]
    return ROOT/'evaluation/runs'/local/'download'/subdir


def arm(cases, persona, suffix, model, environment):
    system = persona + ('\n\n' + suffix if suffix else '')
    requests = []
    for case in cases:
        request = {k:case[k] for k in ('id', 'questions', 'mode')}
        if case['mode'] == 'passage':
            request['source'] = case['source']
        requests.append(request)
    adapter = artifact(model)/'adapter'
    files = {n:digest(adapter/n) for n in MODEL_FILES}
    expected = ADAPTER if model == 'expanded' else read(artifact(model)/'complete.json')['adapter_sha256']
    if files['adapter_model.safetensors'] != expected:
        raise ValueError('Adapter checkpoint mismatch')
    return dict(persona=system, cases=requests, adapter_files=files, environment=environment)


def validate_output(input_path, output, model):
    from transformers import AutoTokenizer
    data = read(input_path)
    adapter = artifact(model)/'adapter'
    for n, expected in data['adapter_files'].items():
        if digest(adapter/n) != expected:
            raise ValueError(f'Local model asset changed: {n}')
    tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
    verify(input_path, output, tokenizer, adapter_sha=data['adapter_files']['adapter_model.safetensors'])


def cached(key, model):
    cache = DEV/'cache'/key
    if not (cache/'verified.json').exists():
        return False
    stamp = read(cache/'verified.json')
    if (digest(cache/'input.json') != key or digest(cache/'complete.json') != stamp['receipt']
            or not re.fullmatch(r'thanvirdiouf/trotsky-9b-dev-[a-f0-9]+/[1-9][0-9]*', stamp['run'])):
        raise ValueError('Invalid cached result')
    validate_output(cache/'input.json', cache, model)
    return True


def notebook(nb, pending, plan_key, modules):
    groups = [(key, base64.b64encode(encode(data)).decode()) for key, data in pending.items()]
    code = (
        "import base64, gc, sys\nfrom pathlib import Path\n"
        "work=Path('/kaggle/temp/adapter_dev')\nwork.mkdir(parents=True, exist_ok=True)\n"
        f"for name, src in {modules!r}.items():\n    (work/name).write_text(src)\n"
        "sys.path.insert(0,str(work))\nimport torch, json\nfrom evaluate_ghost_source_pair import load_model, run\n"
        "out=Path('/kaggle/working/dev_result')\nout.mkdir()\nloaded=None\nassets=None\n"
        f"for key, payload in {groups!r}:\n"
        "    inp=work/'input.json'\n    inp.write_bytes(base64.b64decode(payload))\n"
        "    data=json.loads(inp.read_bytes())\n"
        "    checkpoint=data['adapter_files']['adapter_model.safetensors']\n"
        "    if assets != data['adapter_files']:\n"
        "        loaded=None\n        gc.collect()\n        torch.cuda.empty_cache()\n"
        "        loaded=load_model(data,checkpoint)\n        assets=data['adapter_files']\n"
        "    run(inp,out/key,adapter_sha=checkpoint,loaded=loaded)\n"
        f"(out/'plan.txt').write_text({plan_key!r})\n")
    compile(code, '<private development notebook>', 'exec')
    nb['cells'][0]['source'] = ['Frozen development comparison. Inference only.']
    nb['cells'][-1]['source'] = code.splitlines(True)
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            cell.update(outputs=[], execution_count=None)
    return encode(nb)


def prepare(args):
    groups = batches(bench())
    if not 1 <= args.batch <= len(groups):
        raise ValueError(f'Choose a batch from 1 to {len(groups)}')
    cases = groups[args.batch-1]
    persona = read(ROOT/'config/persona_ghost_expansion.json')['system_prompt']
    suffix = args.suffix_file.read_text().strip() if args.suffix_file else (
        '' if args.candidate != 'expanded' else DEFAULT_SUFFIX)
    meta = read(TEMPLATE/'kernel-metadata.json')
    nb = read(TEMPLATE/meta['code_file'])
    modules = {n:(ROOT/'scripts'/n).read_text() for n in MODULES}
    environment = dict(base=BASE, revision=REV, generation='greedy/no-thinking/256',
                       image=meta['docker_image'], machine=meta['machine_shape'],
                       setup=fingerprint(nb['cells'][1:-1]), runtime=fingerprint(modules))
    inputs, arms, pending = {}, [], {}
    for model, extra in [('expanded', ''), (args.candidate, suffix)]:
        data = arm(cases, persona, extra, model, environment)
        key = fingerprint(data)
        inputs[key] = data
        arms.append({'model':model, 'key':key})
    if arms[0]['key'] == arms[1]['key']:
        raise ValueError('Both conditions are identical')
    for a in arms:
        if not cached(a['key'], a['model']):
            pending[a['key']] = inputs[a['key']]
    # Freeze the scheduled subset too: a partially warm cache gets its own notebook.
    spec = dict(benchmark=BENCH_SHA, batch=args.batch, arms=arms, scheduled=list(pending))
    name = fingerprint(spec)[:16]
    directory = DEV/'plans'/name
    immutable(directory/'plan.json', encode(spec))
    for key, data in inputs.items():
        immutable(directory/(key+'.json'), encode(data))
    if not pending:
        return render_plan(directory)
    meta.update(id=f'{OWNER}/trotsky-9b-dev-{name}', title=f'Trotsky 9B dev {name}',
                kernel_sources=sorted({OWNER+'/'+MODELS[a['model']][2] for a in arms if a['key'] in pending}))
    assert meta['is_private'] is True and meta['enable_gpu'] is True
    bundle = directory/'notebook'
    immutable(bundle/meta['code_file'], notebook(nb, pending, name, modules))
    immutable(bundle/'kernel-metadata.json', encode(meta))
    turns = sum(len(c['questions']) for data in pending.values() for c in data['cases'])
    print(f'Plan {name}. {turns} inference turns scheduled. {len(arms)-len(pending)} cached arms.')
    print(f'./scripts/kaggle kernels push -p {os.path.relpath(bundle, ROOT)} -t 3600')
    print(f'.venv-tokenizer/bin/python scripts/adapter_workflow.py collect {name} --version 1')


def download(run, dest, pattern):
    subprocess.run([str(ROOT/'scripts/kaggle'), 'kernels', 'output', run, '-p', str(dest),
                    '--page-size', '200', '--file-pattern', pattern, '-q'], check=True)


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def reply_lengths(records, planned):
    """Measure visible words after replay. Only a complete run can meet the target."""
    if not 0 < planned or len(records) > planned:
        raise ValueError('Unexpected number of replies')
    counts = [len(r['answer'].split()) if r['finished'] and not r['private_channel']
              and r['answer'].strip() else None for r in records]
    complete = [n for n in counts if n is not None]
    middle = median(complete) if complete else None
    return dict(words=counts, median_words=middle, complete=len(complete),
                truncated=sum(not r['finished'] for r in records),
                skipped=planned-len(records),
                length_target_met=len(complete) == planned and 200 <= middle <= 300)


def cell(text):
    return html.escape(text).replace('|', '&#124;').replace('\n', '<br>')


def display(row):
    if row is None:
        return 'Follow-up skipped'
    if row['private_channel']:
        return 'Private-channel output withheld'
    return (row['answer'] or '(empty answer)') + ('' if row['finished'] else ' [truncated]')


def review_report(cases, pairs, title, labels=('Baseline','Candidate')):
    changed, total = 0, 0
    sections = []
    for case, (left, right) in zip(cases, pairs, strict=True):
        details = []
        for n, question in enumerate(case['questions'], 1):
            total += 1
            old, new = left.get(n), right.get(n)
            a, b = display(old), display(new)
            if (a == b and (old is None) == (new is None)
                    and all((old or {}).get(k) == (new or {}).get(k) for k in ('finished','private_channel'))):
                continue
            changed += 1
            details.extend([f'**Turn {n}.** {cell(question)}', '',
                f'| {labels[0]} | {labels[1]} |', '| --- | --- |', f'| {cell(a)} | {cell(b)} |', '',
                'Requested points: ' + ' • '.join(cell(p) for p in case['points'][n-1]), ''])
        if details:
            sections.extend([f"## {case['id']} ({case['mode']})", '', *details,
                             '<details><summary>Source used for review</summary>', '',
                             cell(case['source']), '', '</details>', ''])
    return '\n'.join([f'# {title}', '', f'{changed} of {total} turns changed. {total-changed} identical.',
        '', 'Score each requested point as full, partial or missing. Record unsupported assertions, '
        'unnecessary refusals and voice separately. Compare standalone and passage results separately.',
        '', *sections]) + '\n'


def grade_sheet(cases, pairs):
    sheet = []
    for case, (left, right) in zip(cases, pairs, strict=True):
        for turn, points in enumerate(case['points'], 1):
            item = dict(case=case['id'], mode=case['mode'], turn=turn, points=points)
            for name, answers in [('baseline', left), ('candidate', right)]:
                answer = display(answers.get(turn))
                item[name] = dict(answer_sha256=fingerprint(answer), grades=[None]*len(points),
                                  unsupported=None, voice_problem=None)
            sheet.append(item)
    return sheet


def summarize(sheet, template):
    if len(sheet) != len(template):
        raise ValueError('Missing review rows')
    totals = {}
    for row, expected in zip(sheet, template):
        for field in ('case','mode','turn','points'):
            if row[field] != expected[field]:
                raise ValueError('Review belongs to different cases or expectations')
        for name in ('baseline','candidate'):
            grade = row[name]
            if grade['answer_sha256'] != expected[name]['answer_sha256']:
                raise ValueError('Review belongs to a different answer')
            marks = grade['grades']
            if (len(marks) != len(row['points']) or any(m not in ('full','partial','missing') for m in marks)
                    or any(type(grade[k]) is not bool for k in ('unsupported','voice_problem'))):
                raise ValueError(f"Finish the review for {row['case']}, turn {row['turn']}, {name}")
            metric = totals.setdefault((row['mode'],name), dict(full=0, partial=0, points=0,
                                            turns=0, unsupported_turns=0, voice_problem_turns=0))
            metric['full'] += marks.count('full')
            metric['partial'] += marks.count('partial')
            metric['points'] += len(marks)
            metric['turns'] += 1
            metric['unsupported_turns'] += grade['unsupported']
            metric['voice_problem_turns'] += grade['voice_problem']
    return {f'{mode} {name}':v for (mode,name),v in totals.items()}


def render_plan(directory, *, score=False):
    plan = read(directory/'plan.json')
    if fingerprint(plan)[:16] != directory.name or plan['benchmark'] != BENCH_SHA:
        raise ValueError('Plan hash mismatch')
    cases = batches(bench())[plan['batch']-1]
    arms = []
    for a in plan['arms']:
        if not cached(a['key'], a['model']):
            raise ValueError('Missing verified arm')
        answers = rows(DEV/'cache'/a['key']/'answers.jsonl')
        arms.append([{r['turn']:r for r in answers if r['case']==c['id']} for c in cases])
    template = grade_sheet(cases, zip(*arms))
    grades = directory/'grades.json'
    if not grades.exists():
        immutable(grades, json.dumps(template, ensure_ascii=False, indent=2).encode())
    if score:
        print(json.dumps(summarize(read(grades), template), indent=2))
        return
    path = directory/'comparison.md'
    links = [f"[{label} transcripts](../../cache/{a['key']}/answers.jsonl)"
             for label, a in zip(('Baseline','Candidate'),plan['arms'],strict=True)]
    report = review_report(cases, zip(*arms), 'Development comparison')
    immutable(path, (report + '\n' + ' · '.join(links) + '\n').encode())
    print(path)


def collect(args):
    if not re.fullmatch('[0-9a-f]{16}', args.plan) or args.version < 1:
        raise ValueError('Specify a prepared plan and a positive saved version')
    directory = DEV/'plans'/args.plan
    plan = read(directory/'plan.json')
    if fingerprint(plan)[:16] != args.plan or plan['benchmark'] != BENCH_SHA:
        raise ValueError('Plan hash mismatch')
    run = f'{OWNER}/trotsky-9b-dev-{args.plan}/{args.version}'
    binding = directory/'collected.json'
    if binding.exists() and read(binding)['run'] != run:
        raise ValueError('Plan already collected from a different saved version')
    if not binding.exists() or not all(cached(a['key'], a['model']) for a in plan['arms']):
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            download(run, Path(temp), '^dev_result/.*$')
            output = Path(temp)/'dev_result'
            if (output/'plan.txt').read_text() != args.plan:
                raise ValueError('Wrong Kaggle plan')
            for key in plan['scheduled']:
                a = next(a for a in plan['arms'] if a['key']==key)
                inp = directory/(key+'.json')
                if digest(inp) != key:
                    raise ValueError('Frozen request changed')
                validate_output(inp, output/key, a['model'])
                dest = DEV/'cache'/key
                immutable(dest/'input.json', inp.read_bytes())
                for n in ('answers.jsonl','complete.json'):
                    immutable(dest/n, (output/key/n).read_bytes())
                receipt = dict(run=run, receipt=digest(dest/'complete.json'))
                if not (dest/'verified.json').exists():
                    immutable(dest/'verified.json', encode(receipt))
        immutable(binding, encode(dict(run=run)))
    render_plan(directory)


def training_report(name):
    from verify_ghost_adapter_run import verify as verify_training
    local, subdir, remote = MODELS[name]
    root = ROOT/'evaluation/runs'/local
    output = artifact(name)
    root.mkdir(exist_ok=True, parents=True)
    options = dict(targeted=name == 'targeted', sustained=name == 'sustained')
    if output.exists():
        verify_training(output, **options)
    else:
        with tempfile.TemporaryDirectory(dir=root) as temp:
            download(f'{OWNER}/{remote}', Path(temp), f'^{subdir}/.*$')
            received = Path(temp)/subdir
            verify_training(received, **options)
            output.parent.mkdir(exist_ok=True)
            if not output.exists():
                received.rename(output)
            verify_training(output, **options)
    if name == 'sustained':
        data = ROOT/'datasets'/local
        cases = read(data/'rubric.json')
        key = read(data/'condition_key.json')
        labels = ('A','B')
    elif name == 'targeted':
        # Assign A/B per conversation using the pre-run key. Preserve this order on follow-ups.
        rubric = read(ROOT/'evaluation/fresh_holdout_ghost_targeted_v1/rubric.json')
        key = read(ROOT/'datasets/ghost_9b_targeted_v1/condition_key.json')
        if len(key) != len(rubric):
            raise ValueError('Bad condition key')
        docs = {r['url'].split('/trotsky/')[-1]: r for r in rows(ROOT/'corpus_mia/documents.jsonl')}
        cases = []
        for c in rubric:
            doc = docs[c['work']]
            if doc['source_sha256'] != c['source_sha256']:
                raise ValueError('Reference source changed')
            blocks = {b['block_id']:b['text'] for b in doc['blocks']}
            cases.append(dict(c, source=doc['title']+'\n'+doc['url']+'\n'+'\n'.join(blocks[b] for b in c['blocks'])))
        labels = ('A','B')
    else:
        # First six development cases are the archived standalone comparison.
        cases = bench()[:6]
        key = [dict(A='prior', B='expanded') for c in cases]
        labels = ('Earlier adapter','Expanded adapter')
    saved = {n:rows(output/(n+'.jsonl')) for n in ('prior','expanded')}
    pairs = []
    for i, c in enumerate(cases):
        if set(key[i].values()) != set(saved):
            raise ValueError('Invalid comparison mapping')
        pair = []
        for label in ('A','B'):
            selected = {}
            for r in saved[key[i][label]]:
                if r['index'] == i:
                    selected[r['turn']] = dict(r, answer=r['text'])
            pair.append(selected)
        pairs.append(pair)
    report = root/'comparison.md'
    immutable(report, review_report(cases,pairs,'Saved adapter comparison',labels).encode())
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('list', help='List frozen development batches and turn counts')
    stage = commands.add_parser('prepare', help='Stage a private notebook or reuse verified cached answers')
    stage.add_argument('--batch', type=int, required=True)
    stage.add_argument('--candidate', choices=MODELS, default='expanded')
    stage.add_argument('--suffix-file', type=Path, help='Candidate system-prompt addition')
    get = commands.add_parser('collect', help='Download exact notebook version once, verify, cache, and compare')
    get.add_argument('plan')
    get.add_argument('--version', type=int, required=True)
    score = commands.add_parser('score', help='Summarize a completed grades.json against the verified answers')
    score.add_argument('plan')
    train = commands.add_parser('collect-training', help='Collect the exact existing training job and compare adapters')
    train.add_argument('model', choices=MODELS)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Verification requires Python assertions enabled')
    if args.command == 'list':
        for n, group in enumerate(batches(bench()),1):
            print(f'Batch {n}: {sum(len(c["questions"]) for c in group)} turns per arm; '
                  + ', '.join(c['id'] for c in group))
    elif args.command == 'prepare':
        prepare(args)
    elif args.command == 'collect':
        collect(args)
    elif args.command == 'score':
        if not re.fullmatch('[0-9a-f]{16}', args.plan):
            parser.error('Invalid plan ID')
        render_plan(DEV/'plans'/args.plan, score=True)
    else:
        training_report(args.model)


if __name__ == '__main__':
    main()
