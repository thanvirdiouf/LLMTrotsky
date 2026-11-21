"""Train the private ghost LoRA on a pinned 9B base, then compare its saved weights."""
import gc
import hashlib
import json
from pathlib import Path
import random

BASE = 'Qwen/Qwen3.5-9B'
REV = 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'
OLD_WEIGHT_SHA = '2bd770f8dcda0a6a6d5703a66c8ae39aeddbc1bb354ebefec1c10ec4ba80076b'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(inputs, output, *, reference_sha=OLD_WEIGHT_SHA, evaluate_base=True):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from kbit_preparation import prepare_frozen_quantized_base
    from training_masks import encode_assistant_example, collate_examples

    output.mkdir(exist_ok=False, parents=True)
    manifest = json.loads((inputs/'manifest.json').read_text())
    for name, expected in manifest['files'].items():
        if digest(inputs/name) != expected:
            raise ValueError('Changed frozen input: '+name)
    rows = [json.loads(s) for s in (inputs/'train.jsonl').read_text().splitlines()]
    questions = json.loads((inputs/'questions.json').read_text())
    ref = None
    for weight in Path('/kaggle/input').rglob('adapter_model.safetensors'):
        if digest(weight) == reference_sha:
            ref = weight.parent
            break
    if ref is None:
        raise ValueError('Missing the specified control adapter')
    cfg = json.loads((ref/'adapter_config.json').read_text())
    assert cfg['revision'] == REV and cfg['base_model_name_or_path'] == BASE
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REV)
    encoded = [encode_assistant_example(tokenizer, r['messages'], 1024, r['id']) for r in rows]
    assert len(encoded)==manifest['rows'] and all(not e['dropped'] for e in encoded)
    assert sum(e['supervised_tokens'] for e in encoded)==manifest['supervised_tokens']
    quant = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                               bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)

    def load_base(training=False):
        base = AutoModelForCausalLM.from_pretrained(BASE, revision=REV, dtype=torch.float16,
            device_map={'':0}, attn_implementation='sdpa', quantization_config=quant)
        return prepare_frozen_quantized_base(base, dtype=torch.float16, device=torch.device('cuda:0'),
                                             prepare_kbit=prepare_model_for_kbit_training, training=training)

    def evaluate(model, name):
        model.eval()
        model.config.use_cache = True
        with (output/(name+'.jsonl')).open('x') as stream:
            for i, case in enumerate(questions):
                # Legacy cases are lists of questions. New paired cases carry the
                # fixed evaluation persona separately from the training rows.
                if isinstance(case, dict):
                    conversation = case['questions']
                    messages = [{'role':'system','content':case['system']}]
                else:
                    conversation = case
                    messages = [rows[0]['messages'][0]]
                for turn, question in enumerate(conversation, 1):
                    messages.append({'role':'user','content':question})
                    ids = tokenizer.apply_chat_template(messages, enable_thinking=False, add_generation_prompt=True,
                            return_tensors='pt', tokenize=True, return_dict=False).to('cuda:0')
                    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
                        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                            max_new_tokens=256, pad_token_id=tokenizer.pad_token_id, eos_token_id=248046, logits_to_keep=1)
                    response = out[0,ids.shape[1]:].tolist()
                    text = tokenizer.decode(response,skip_special_tokens=True)
                    private = '<think>' in text or '</think>' in text
                    token_bytes = json.dumps(ids[0].tolist(),separators=(',',':')).encode()
                    stream.write(json.dumps({'index':i,'turn':turn,'prompt_sha256':hashlib.sha256(token_bytes).hexdigest(),
                        'text':'' if private else text,'private_channel':private,
                        'finished':response[-1]==248046,'tokens':len(response)},ensure_ascii=False)+'\n')
                    stream.flush()
                    if private or response[-1] != 248046:
                        break
                    messages.append({'role':'assistant','content':text})

    control = load_base()
    if evaluate_base:
        evaluate(control, 'base')
    control = PeftModel.from_pretrained(control,ref,is_trainable=False)
    evaluate(control, 'prior')
    del control
    gc.collect()
    torch.cuda.empty_cache()
    set_seed(42)
    model = get_peft_model(load_base(True), LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,
        bias='none',task_type='CAUSAL_LM',target_modules=cfg['target_modules']),revision=REV)
    model.peft_config['default'].base_model_name_or_path = BASE
    trainable = dict((n,p) for n,p in model.named_parameters() if p.requires_grad)
    if len(trainable)!=496 or any('.lora_' not in n for n in trainable):
        raise RuntimeError('Unexpected trainable parameter set')
    for param in trainable.values():
        param.data = param.data.float()
    opt = torch.optim.AdamW(trainable.values(),lr=1e-4,weight_decay=0)
    scaler = torch.amp.GradScaler('cuda',init_scale=1.)
    order = list(range(len(rows)))
    random.Random(42).shuffle(order)
    model.train()
    with (output/'training.jsonl').open('x') as stream:
        for step, index in enumerate(order,1):
            opt.zero_grad(set_to_none=True)
            batch = {k:v.to('cuda:0') for k,v in collate_examples([encoded[index]],tokenizer.pad_token_id,as_tensors=True).items()}
            with torch.autocast('cuda',dtype=torch.float16):
                loss = model(**batch,use_cache=False).loss
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss')
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(trainable.values(),1.,error_if_nonfinite=True)
            if norm.item() <= 0 or any(p.grad is None for p in trainable.values()):
                raise ValueError('Missing adapter gradients')
            scaler.step(opt)
            scaler.update()
            if int(opt.state[param]['step'].item())!=step:
                raise ValueError('Skipped optimizer update')
            stream.write(json.dumps({'step':step,'id':rows[index]['id'],'loss':loss.item(),'norm':norm.item()})+'\n')
            stream.flush()
            if step%25==0:print('Completed updates',step,flush=True)
    dest=output/'adapter'
    model.save_pretrained(dest,safe_serialization=True)
    tokenizer.save_pretrained(dest)
    del model,opt,trainable,param,batch,loss
    gc.collect()
    torch.cuda.empty_cache()
    reloaded=PeftModel.from_pretrained(load_base(),dest,is_trainable=False)
    evaluate(reloaded,'expanded')
    (output/'complete.json').write_text(json.dumps({'steps':len(rows),'adapter_sha256':digest(dest/'adapter_model.safetensors'),
        'input_manifest_sha256':digest(inputs/'manifest.json'),'reference_adapter_sha256':reference_sha,'questions':len(questions)}))
