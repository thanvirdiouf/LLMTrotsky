"""Freeze the private training notebook and tokenizer-verified exposure manifest."""
import ast
import base64
from collections import Counter
import json
import lzma
from pathlib import Path
import subprocess
import sys

from prepare_ghost_adapter_data import ROOT, OUT, read_rows, sha

ARCHIVE = '8f99d91cd0e33ba7201bfd6fbe2a87d6c2c54552'
STAGE = ROOT/'training/kaggle_cli/ghost_9b_expanded_v1'
PRIVATE = ROOT/'training/ghost_9b_v1'


def build():
    from transformers import AutoTokenizer
    PRIVATE.mkdir(exist_ok=True,parents=True)
    mask_code = subprocess.check_output(['git','show',ARCHIVE+':scripts/training_masks.py'],cwd=ROOT)
    (PRIVATE/'training_masks.py').write_bytes(mask_code)
    sys.path.insert(0,str(PRIVATE))
    from training_masks import encode_assistant_example
    old = ROOT/'evaluation/runs/kaggle_data_revision_v2_v1/results/final_adapter'
    tokenizer = AutoTokenizer.from_pretrained(old,local_files_only=True)
    records = read_rows(OUT/'records.jsonl')
    counts = Counter(r['origin'] for r in records)
    if not counts['reviewed_addition']:
        raise ValueError('Review additions before freezing training')
    rows = [{'id':r['id'],'messages':r['messages']} for r in records]
    enc = [encode_assistant_example(tokenizer,r['messages'],1024,r['id']) for r in rows]
    if any(e['dropped'] for e in enc):
        raise ValueError('Overflow: '+str([e['example_id'] for e in enc if e['dropped']]))
    holdout = json.loads((OUT/'holdout.json').read_text())
    questions = [[r[k] for k in ('question','followup') if k in r] for r in holdout]
    files={'train.jsonl':''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows).encode(),
           'questions.json':json.dumps(questions,ensure_ascii=False).encode(),
           'training_masks.py':mask_code,
           'kbit_preparation.py':(ROOT/'scripts/kbit_preparation.py').read_bytes(),
           'train_ghost_adapter.py':(ROOT/'scripts/train_ghost_adapter.py').read_bytes()}
    manifest = {'files':{k:sha(v) for k,v in files.items()},'rows':len(rows),'origins':counts,
                'supervised_tokens':sum(e['supervised_tokens'] for e in enc),'holdout_sha256':sha((OUT/'holdout.json').read_bytes())}
    files['manifest.json']=json.dumps(manifest,sort_keys=True).encode()
    parent=ROOT/'training/kaggle_cli/ghost_review_chat_v18'
    meta=json.loads((parent/'kernel-metadata.json').read_text())
    meta.pop('id_no',None)
    meta.update(id='thanvirdiouf/trotsky-9b-expanded-adapter',title='Trotsky 9B expanded adapter',
                kernel_sources=['thanvirdiouf/trotsky-data-revision-v2-50-updates/1'])
    nb=json.loads((parent/meta['code_file']).read_text())
    nb['cells'][0]['source']=['Private 9B QLoRA. One pass over the frozen data and the same standalone questions for three model conditions.']
    packed={n:base64.b85encode(lzma.compress(v)).decode() for n,v in files.items()}
    script="""import base64,lzma,sys
from pathlib import Path
root=Path('/kaggle/temp/ghost_training')
root.mkdir(parents=True,exist_ok=True)
for name,value in packed.items():
    (root/name).write_bytes(lzma.decompress(base64.b85decode(value)))
sys.path.insert(0,str(root))
from train_ghost_adapter import run
run(root,Path('/kaggle/working/ghost_9b_result'))
"""
    code='packed='+repr(packed)+'\n'+script
    ast.parse(code)
    nb['cells'][-1]['source']=code.splitlines(True)
    STAGE.mkdir(parents=True,exist_ok=True)
    for path,raw in [(STAGE/meta['code_file'],json.dumps(nb).encode()),(STAGE/'kernel-metadata.json',json.dumps(meta).encode()),
                     (OUT/'run_manifest.json',files['manifest.json'])]:
        if path.exists() and path.read_bytes()!=raw:raise ValueError('Frozen file changed: '+str(path))
        path.write_bytes(raw)
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':build()
