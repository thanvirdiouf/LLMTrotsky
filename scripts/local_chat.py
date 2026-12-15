"""Offline terminal chat for the private expanded adapter preview."""
import argparse
import hashlib
import json
import os
from pathlib import Path

BASE = 'Qwen/Qwen3.5-9B'
REV = 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'
ADAPTER = '24fdccbb330f7c2ad2a072d3e64ca5a435d2c87790587e0b6ab366c81f82ea60'
LIMIT = 4096
REPLY = 256
FILES = {'adapter_config.json', 'adapter_model.safetensors', 'chat_template.jinja',
         'tokenizer.json', 'tokenizer_config.json', 'SYSTEM_PROMPT.txt', 'local_chat.py',
         'kbit_preparation.py', 'README.md', 'PROJECT_NOTICE.md', 'LICENSE'}


def check(root):
    hashes = json.loads((root/'checksums.json').read_bytes())
    if set(hashes) != FILES or hashes['adapter_model.safetensors'] != ADAPTER:
        raise ValueError('Unexpected preview manifest')
    for name, expected in hashes.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Checksum mismatch for ' + name)
    cfg = json.loads((root/'adapter_config.json').read_bytes())
    if (cfg['base_model_name_or_path'], cfg['revision']) != (BASE, REV):
        raise ValueError('Wrong base model or revision')
    return (root/'SYSTEM_PROMPT.txt').read_text(encoding='utf8').rstrip('\n')


def load(root, fetch=False):
    if not fetch:
        os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel, prepare_model_for_kbit_training
    from kbit_preparation import prepare_frozen_quantized_base

    if not torch.cuda.is_available():
        raise RuntimeError('This preview requires an NVIDIA GPU with CUDA.')
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    if tok.eos_token_id != 248046:
        raise ValueError('Unexpected tokenizer')
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    base = AutoModelForCausalLM.from_pretrained(BASE, revision=REV, local_files_only=not fetch,
        dtype=torch.float16, attn_implementation='sdpa', device_map={'': 0}, quantization_config=quant)
    base = prepare_frozen_quantized_base(base, dtype=torch.float16, device=torch.device('cuda:0'),
                                        prepare_kbit=prepare_model_for_kbit_training, training=False)
    model = PeftModel.from_pretrained(base, root, is_trainable=False, local_files_only=True).eval()
    model.config.use_cache = True
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError('Unexpected trainable weights')

    @torch.inference_mode()
    def generate(prompt):
        ids = torch.tensor([prompt], device='cuda:0')
        with torch.autocast('cuda', dtype=torch.float16):
            seq = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                do_sample=False, max_new_tokens=REPLY, logits_to_keep=1,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        return seq[0, len(prompt):].tolist()

    return tok, generate


def chat(system, tok, generate, ask=input, emit=print):
    messages = [dict(role='system', content=system)]
    controls = tuple(tok.all_special_tokens) + ('<think>', '</think>')
    while True:
        try:
            question = ask('You> ').strip()
        except (EOFError, KeyboardInterrupt):
            return
        if question == '/quit':
            return
        if question == '/reset':
            del messages[1:]
            emit('Conversation cleared.')
            continue
        if not question:
            continue
        if any(marker in question for marker in controls):
            emit('Remove chat control tokens and try again.')
            continue
        user = dict(role='user', content=question)
        prompt = tok.apply_chat_template(messages + [user], tokenize=True, enable_thinking=False,
                                         add_generation_prompt=True, return_dict=False)
        if len(prompt) + REPLY > LIMIT:
            emit('Context full. Shorten your message or use /reset.')
            continue
        ids = generate(prompt)
        if not ids or ids[-1] != tok.eos_token_id:
            emit('Reply incomplete. Turn discarded. Try a narrower question.')
            continue
        answer = tok.decode(ids[:-1], skip_special_tokens=False)
        if not answer.strip() or any(marker in answer for marker in controls):
            emit('Invalid reply. Turn discarded.')
            continue
        messages.extend([user, dict(role='assistant', content=answer)])
        emit('Trotsky> ' + answer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--check', action='store_true', help='Check package files without loading a model.')
    group.add_argument('--fetch-base', action='store_true', help='Allow downloading the pinned base from Hugging Face.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    system = check(root)
    if args.check:
        print('Preview checksums verified. Base required:', BASE, REV)
        return
    print('Fictional present-day Trotsky. Historical details may be wrong. /reset clears history. /quit exits.')
    chat(system, *load(root, args.fetch_base))


if __name__ == '__main__':
    main()
