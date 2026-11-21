"""Paired passage-present and standalone inference with the frozen expanded 9B adapter."""
import hashlib
import json
from pathlib import Path

from train_ghost_adapter import BASE, REV, digest

ADAPTER = '24fdccbb330f7c2ad2a072d3e64ca5a435d2c87790587e0b6ab366c81f82ea60'
MODES = ('standalone', 'passage')


def start_chat(persona, case, mode):
    if mode not in MODES:
        raise ValueError(mode)
    context = persona
    if mode == 'passage':
        context += '\n\nSource excerpt\n' + case['source']
    return [{'role': 'system', 'content': context}]


def prompt_tokens(tokenizer, messages):
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         enable_thinking=False, return_dict=False)


def token_digest(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(',', ':')).encode()).hexdigest()


def load_model(data, adapter_sha):
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from kbit_preparation import prepare_frozen_quantized_base

    adapter = next(p.parent for p in Path('/kaggle/input').rglob('adapter_model.safetensors')
                   if digest(p) == adapter_sha)
    config = json.loads((adapter/'adapter_config.json').read_text())
    assert (config['base_model_name_or_path'], config['revision']) == (BASE, REV)
    for filename, expected in data.get('adapter_files', {}).items():
        assert digest(adapter/filename) == expected
    tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    set_seed(42)
    base = AutoModelForCausalLM.from_pretrained(BASE, revision=REV, device_map={'': 0},
        dtype=torch.float16, attn_implementation='sdpa', quantization_config=quant)
    base = prepare_frozen_quantized_base(base, dtype=torch.float16, device=torch.device('cuda:0'),
                                         prepare_kbit=prepare_model_for_kbit_training, training=False)
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False).eval()
    model.config.use_cache = True
    assert not any(p.requires_grad for p in model.parameters())
    return model, tokenizer


def run(input_file, output, *, adapter_sha=ADAPTER, loaded=None):
    import torch

    data = json.loads(input_file.read_text())
    model, tokenizer = loaded if loaded is not None else load_model(data, adapter_sha)
    assert 0 < sum(len(c['questions']) * (1 if 'mode' in c else 2) for c in data['cases']) <= 10
    output.mkdir(parents=True, exist_ok=False)
    with (output/'answers.jsonl').open('x') as stream:
        for i, case in enumerate(data['cases']):
            for mode in ([case['mode']] if 'mode' in case else MODES[::1 if i % 2 == 0 else -1]):
                chat = start_chat(data['persona'], case, mode)
                for turn, question in enumerate(case['questions'], 1):
                    chat.append({'role': 'user', 'content': question})
                    prompt = prompt_tokens(tokenizer, chat)
                    if len(prompt) > 4096:
                        raise ValueError('Prompt too long')
                    ids = torch.tensor([prompt], device='cuda:0')
                    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
                        seq = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                            do_sample=False, max_new_tokens=256, pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=248046, logits_to_keep=1)
                    generated = seq[0, len(prompt):].tolist()
                    answer = tokenizer.decode(generated, skip_special_tokens=True)
                    private = '<think>' in answer or '</think>' in answer
                    finished = generated[-1] == 248046
                    row = dict(case=case['id'], mode=mode, turn=turn, prompt_sha256=token_digest(prompt),
                               input_tokens=len(prompt), output_tokens=len(generated), finished=finished,
                               private_channel=private, answer='' if private else answer)
                    stream.write(json.dumps(row, ensure_ascii=False)+'\n')
                    stream.flush()
                    if private or not finished or not answer.strip():
                        break
                    chat.append({'role': 'assistant', 'content': answer})
    (output/'complete.json').write_text(json.dumps(dict(
        input_sha256=digest(input_file), adapter_sha256=adapter_sha, base=BASE, revision=REV,
        answers_sha256=digest(output/'answers.jsonl'))))


def verify(input_file, output, tokenizer, *, adapter_sha=ADAPTER):
    receipt = json.loads((output/'complete.json').read_text())
    answers = output/'answers.jsonl'
    assert receipt == dict(input_sha256=digest(input_file), adapter_sha256=adapter_sha, base=BASE,
                           revision=REV, answers_sha256=digest(answers))
    data = json.loads(input_file.read_text())
    rows = [json.loads(line) for line in answers.read_text().splitlines()]
    by_turn = {(r['case'], r['mode'], r['turn']): r for r in rows}
    seen = set()
    for case in data['cases']:
        for mode in ([case['mode']] if 'mode' in case else MODES):
            chat = start_chat(data['persona'], case, mode)
            for turn, question in enumerate(case['questions'], 1):
                key = case['id'], mode, turn
                row = by_turn[key]
                seen.add(key)
                chat.append({'role': 'user', 'content': question})
                tokens = prompt_tokens(tokenizer, chat)
                assert (row['input_tokens'], row['prompt_sha256']) == (len(tokens), token_digest(tokens))
                assert 0 < row['output_tokens'] <= 256
                assert row['finished'] or row['output_tokens'] == 256
                assert not row['private_channel'] or not row['answer']
                if row['private_channel'] or not row['finished'] or not row['answer'].strip():
                    break
                chat.append({'role': 'assistant', 'content': row['answer']})
    assert seen == set(by_turn) and len(seen) == len(rows)
    return len(rows)


if __name__ == '__main__':
    import argparse
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser(description='Verify downloaded paired inference and replay its prompts')
    parser.add_argument('inputs', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('tokenizer', type=Path)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    print('Verified replies:', verify(args.inputs, args.output, tok))
