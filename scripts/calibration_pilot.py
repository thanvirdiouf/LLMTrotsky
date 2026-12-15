"""One bounded continuation of a verified adapter, with separate standalone chats."""
import gc
import json
import math
import random
from pathlib import Path

from evaluate_ghost_source_pair import ADAPTER, BASE, REV, digest, prompt_tokens, run as evaluate
from kbit_preparation import prepare_frozen_quantized_base

STEPS = 18
LR = 2e-5
TOKENS = 672


def order():
    indices = list(range(STEPS))
    random.Random(42).shuffle(indices)
    return indices


def verify_log(ids, log):
    if len(ids) != STEPS or len(set(ids)) != STEPS or len(log) != STEPS:
        raise ValueError('Expected one update for each distinct calibration row')
    for step, (index, row) in enumerate(zip(order(), log), 1):
        if (row['step'] != step or row['id'] != ids[index] or row['lr'] != LR
                or not math.isfinite(row['loss']) or row['loss'] < 0
                or not math.isfinite(row['norm']) or row['norm'] <= 0):
            raise ValueError(f'Invalid calibration update {step}')


def check_loaded(model, path, training):
    """Compare actual loaded tensors with the on-disk adapter, including on reload."""
    import torch
    from safetensors import safe_open

    params = {}
    for name, param in model.named_parameters():
        is_lora = '.lora_A.default.' in name or '.lora_B.default.' in name
        if param.requires_grad != (training and is_lora) or str(param.device) != 'cuda:0':
            raise ValueError(f'Unexpected parameter state for {name}')
        if is_lora:
            params[name.replace('.default.weight', '.weight')] = param
    with safe_open(path, framework='pt', device='cpu') as saved:
        if len(params) != 496 or set(params) != set(saved.keys()):
            raise ValueError('Adapter parameter set changed')
        for name, param in params.items():
            if not torch.equal(param.detach().cpu(), saved.get_tensor(name)):
                raise ValueError(f'Unexpected adapter value for {name}')
    return list(params.values())


def fit(model, tokenizer, source, rows, out):
    import torch
    from training_masks import encode_assistant_example, collate_examples

    params = check_loaded(model, source, True)
    examples = []
    for row in rows:
        chat = row['messages']
        item = encode_assistant_example(tokenizer, chat, 1024, row['id'])
        if item['dropped'] or len(chat) != 3:
            raise ValueError('Expected a single complete answer')
        span, = item['assistant_spans']
        if item['input_ids'][:span['start']] != prompt_tokens(tokenizer, chat[:2]):
            raise ValueError('Training prefix differs from generation')
        examples.append(item)
    if len(rows) != STEPS or sum(e['supervised_tokens'] for e in examples) != TOKENS:
        raise ValueError('Training budget differs from plan')
    model.train()
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0)
    scaler = torch.amp.GradScaler('cuda', init_scale=1.)
    log = []
    with (out/'training.jsonl').open('x') as stream:
        for step, i in enumerate(order(), 1):
            optimizer.zero_grad(set_to_none=True)
            batch = collate_examples([examples[i]], tokenizer.pad_token_id, as_tensors=True)
            with torch.autocast('cuda', dtype=torch.float16):
                loss = model(**{k: v.to('cuda:0') for k, v in batch.items()}, use_cache=False).loss
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            if norm.item() <= 0 or any(p.grad is None for p in params):
                raise ValueError('Missing gradients')
            scaler.step(optimizer)
            scaler.update()
            if any(optimizer.state[p]['step'].item() != step for p in params):
                raise ValueError('Skipped update')
            log.append(dict(step=step, id=rows[i]['id'], lr=optimizer.param_groups[0]['lr'],
                            loss=loss.item(), norm=norm.item()))
            stream.write(json.dumps(log[-1])+'\n')
            stream.flush()
    verify_log([r['id'] for r in rows], log)
    model.save_pretrained(out/'adapter', safe_serialization=True)
    tokenizer.save_pretrained(out/'adapter')


def run(inputs, out):
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

    checks = json.loads((inputs/'manifest.json').read_bytes())
    ref = next(p.parent for p in Path('/kaggle/input').rglob('adapter_model.safetensors')
               if digest(p) == ADAPTER)
    for root, group in [(inputs, 'files'), (ref, 'reference')]:
        if any(digest(root/name) != value for name, value in checks[group].items()):
            raise ValueError(f'Unexpected {group}')
    tok = AutoTokenizer.from_pretrained(ref, local_files_only=True)
    rows = list(map(json.loads, (inputs/'train.jsonl').read_text().splitlines()))
    requests = inputs/'requests.json'
    cases = json.loads(requests.read_bytes())['cases']
    if [len(c['questions']) for c in cases] != [3, 2] or any(c['mode'] != 'standalone' for c in cases):
        raise ValueError('Unexpected comparison')
    out.mkdir()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    for stage in ('reference', 'train', 'candidate'):
        set_seed(42)
        training = stage == 'train'
        directory = out/'adapter' if stage == 'candidate' else ref
        weight = directory/'adapter_model.safetensors'
        cfg = json.loads((directory/'adapter_config.json').read_bytes())
        if (cfg['base_model_name_or_path'], cfg['revision']) != (BASE, REV):
            raise ValueError('Wrong base')
        base = AutoModelForCausalLM.from_pretrained(BASE, revision=REV, device_map={'': 0},
            dtype=torch.float16, attn_implementation='sdpa', quantization_config=quant)
        base = prepare_frozen_quantized_base(base, dtype=torch.float16, device=torch.device('cuda:0'),
            prepare_kbit=prepare_model_for_kbit_training, training=training)
        model = PeftModel.from_pretrained(base, directory, is_trainable=training)
        if training:
            fit(model, tok, weight, rows, out)
        else:
            check_loaded(model, weight, False)
            model.eval()
            model.config.use_cache = True
            evaluate(requests, out/stage, adapter_sha=digest(weight), loaded=(model, tok))
        del model, base
        gc.collect()
        torch.cuda.empty_cache()
    if digest(ref/'adapter_model.safetensors') != ADAPTER:
        raise ValueError('Reference changed')
    (out/'manifest.sha256').write_text(digest(inputs/'manifest.json'))
