"""Check a downloaded run, its adapter and actual exposure before private delivery."""
import hashlib
import json
from pathlib import Path
import random
import re
import zipfile

import numpy as np
from safetensors import safe_open

from prepare_ghost_adapter_data import OUT, ROOT, read_rows, sha
from train_ghost_adapter import BASE, REV, OLD_WEIGHT_SHA


def verify(directory, *, targeted=False):
    dataset = ROOT/'datasets/ghost_9b_targeted_v1' if targeted else OUT
    reference_sha = OLD_WEIGHT_SHA
    if targeted:
        from evaluate_ghost_source_pair import ADAPTER
        reference_sha = ADAPTER
    complete = json.loads((directory/'complete.json').read_text())
    manifest_path = dataset/'run_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert complete['input_manifest_sha256'] == sha(manifest_path.read_bytes())
    assert complete['reference_adapter_sha256'] == reference_sha
    holdout = ROOT/'evaluation/fresh_holdout_ghost_targeted_v1/rubric.json' if targeted else OUT/'holdout.json'
    assert manifest['holdout_sha256'] == sha(holdout.read_bytes())
    records = read_rows(dataset/'records.jsonl')
    train = ''.join(json.dumps({'id':r['id'],'messages':r['messages']},ensure_ascii=False)+'\n' for r in records)
    assert sha(train.encode()) == manifest['files']['train.jsonl']
    order = [r['id'] for r in records]
    random.Random(42).shuffle(order)
    log = read_rows(directory/'training.jsonl')
    assert len(log)==len(records)==complete['steps']==manifest['rows']
    for i, (ident, row) in enumerate(zip(order,log,strict=True),1):
        assert row['step']==i and row['id']==ident and np.isfinite(row['loss']) and np.isfinite(row['norm']) and row['norm']>0
    adapter = directory/'adapter'
    cfg = json.loads((adapter/'adapter_config.json').read_text())
    assert cfg['revision']==REV and cfg['base_model_name_or_path']==BASE and cfg['r']==8
    weight=adapter/'adapter_model.safetensors'
    assert sha(weight.read_bytes()) == complete['adapter_sha256'] != reference_sha
    with safe_open(weight,framework='np') as f:
        assert len(f.keys())==496
        for key in f.keys():
            name=key.removeprefix('base_model.model.').rsplit('.lora_',1)[0]
            assert re.fullmatch(cfg['target_modules'],name)
            value=f.get_tensor(key)
            assert value.ndim==2 and np.isfinite(value).all()
            if key.endswith('.lora_A.weight'):
                assert value.shape[0]==cfg['r'] and key.replace('.lora_A.', '.lora_B.') in f.keys()
            else:
                assert key.endswith('.lora_B.weight') and value.shape[1]==cfg['r'] and np.any(value)
    cases=json.loads(holdout.read_text())
    assert len(cases)==complete['questions']
    if targeted:
        from transformers import AutoTokenizer
        from evaluate_ghost_source_pair import prompt_tokens, token_digest
        tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
        payload = (dataset/'questions.json').read_bytes()
        assert sha(payload) == manifest['files']['questions.json']
        requests = json.loads(payload)
        assert [r['questions'] for r in requests] == [c['questions'] for c in cases]
    for name in (('prior','expanded') if targeted else ('base','prior','expanded')):
        output=read_rows(directory/(name+'.jsonl'))
        assert len({(row['index'],row['turn']) for row in output})==len(output)
        by_turn={(row['index'],row['turn']):row for row in output}
        if targeted:
            expected = set()
            for i, request in enumerate(requests):
                chat = [{'role':'system','content':request['system']}]
                for turn, question in enumerate(request['questions'],1):
                    expected.add((i,turn))
                    row = by_turn[i,turn]
                    chat.append({'role':'user','content':question})
                    assert token_digest(prompt_tokens(tokenizer,chat)) == row['prompt_sha256']
                    assert row['finished'] or row['tokens']==256
                    assert not row['private_channel'] or not row['text']
                    if not row['finished'] or row['private_channel']:
                        break
                    chat.append({'role':'assistant','content':row['text']})
            assert set(by_turn)==expected
        for i,case in enumerate(cases):
            first=by_turn[i,1]
            if 'followup' in case and first['finished'] and not first['private_channel']:assert (i,2) in by_turn
        assert all(0<=r['index']<len(cases) and r['turn'] in (1,2) and 1<=r['tokens']<=256 for r in output)
    return complete


def package(directory, *, targeted=False):
    complete=verify(directory, targeted=targeted)
    adapter=directory/'adapter'
    prompt=json.loads((ROOT/'config/persona_ghost_expansion.json').read_text())['system_prompt']
    suffix = 'targeted' if targeted else 'expanded'
    target=ROOT/f'delivery/trotsky-qwen3.5-9b-ghost-{suffix}.zip'
    target.parent.mkdir(exist_ok=True)
    # Replace only after all files round-trip.
    temp=target.with_suffix('.tmp')
    allowed=('adapter_config.json','adapter_model.safetensors','tokenizer_config.json','tokenizer.json','chat_template.jinja')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name in allowed:z.write(adapter/name,name)
        z.writestr('SYSTEM_PROMPT.txt',prompt+'\n')
        z.write(ROOT/'NOTICE.md','PROJECT_NOTICE.md')
        z.writestr('LOAD.txt',f"""Private {suffix} LoRA for {BASE} at revision {REV}
Extract the archive. With Transformers 5.20.2, PEFT 0.21.2 and the base available:

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from pathlib import Path
    import torch
    base = AutoModelForCausalLM.from_pretrained("{BASE}", revision="{REV}", device_map="auto", dtype="auto")
    model = PeftModel.from_pretrained(base, ".", is_trainable=False).eval()
    tok = AutoTokenizer.from_pretrained(".")
    messages = [{{"role":"system","content":Path("SYSTEM_PROMPT.txt").read_text()}},
                {{"role":"user","content":"How should I read a historical prediction?"}}]
    ids = tok.apply_chat_template(messages, enable_thinking=False, add_generation_prompt=True,
              tokenize=True, return_dict=False, return_tensors="pt").to(model.get_input_embeddings().weight.device)
    with torch.inference_mode():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=256)
    print(tok.decode(out[0,ids.shape[1]:], skip_special_tokens=True))

Completed optimizer updates: {complete['steps']}
Adapter SHA-256: {complete['adapter_sha256']}
""")
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None and all(z.read(n)==(adapter/n).read_bytes() for n in allowed)
    temp.replace(target)
    return target


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--targeted',action='store_true',help='Verify the matched targeted revision and replay its paired prompts')
    args=parser.parse_args()
    print(package(args.directory,targeted=args.targeted))
