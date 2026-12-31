"""Run or replay one standalone chat. Keep prior turns intact until a budget stops it."""
from evaluate_ghost_source_pair import prompt_tokens, token_digest

CONTEXT = 4096
REPLY = 512


def _decode(tokenizer, ids):
    eos = tokenizer.eos_token_id
    if (not isinstance(ids, list) or not 1 <= len(ids) <= REPLY
            or any(type(i) is not int or i < 0 for i in ids) or eos in ids[:-1]
            or (ids[-1] != eos and len(ids) != REPLY)):
        raise ValueError('Invalid completion length or end token')
    raw = tokenizer.decode(ids, skip_special_tokens=False).casefold()
    private = '<think>' in raw or '</think>' in raw
    return dict(output_tokens=len(ids), finished=ids[-1] == eos, private_channel=private,
                tokens=None if private else ids,
                answer='' if private else tokenizer.decode(ids, skip_special_tokens=True))


def _walk(tokenizer, persona, questions, complete):
    if not 1 <= len(questions) <= 10:
        raise ValueError('Expected one to ten turns')
    chat = [dict(role='system', content=persona)]
    rows = []
    for turn, question in enumerate(questions, 1):
        chat.append(dict(role='user', content=question))
        prompt = prompt_tokens(tokenizer, chat)
        if len(prompt) + REPLY > CONTEXT:
            return dict(rows=rows, stop='context', blocked_tokens=len(prompt),
                        blocked_sha256=token_digest(prompt))
        row = dict(turn=turn, input_tokens=len(prompt), prompt_sha256=token_digest(prompt),
                   **complete(prompt, turn))
        rows.append(row)
        if row['private_channel']:
            return dict(rows=rows, stop='private')
        if not row['finished']:
            return dict(rows=rows, stop='truncated')
        if not row['answer'].strip():
            return dict(rows=rows, stop='empty')
        chat.append(dict(role='assistant', content=row['answer']))
    return dict(rows=rows, stop='complete')


def run_thread(tokenizer, persona, questions, generate):
    return _walk(tokenizer, persona, questions,
                 lambda prompt, turn: _decode(tokenizer, generate(prompt, turn)))


def verify_thread(tokenizer, persona, questions, result):
    """Rebuild prompts and visible text. Only metadata survives a private completion."""
    def replay(prompt, turn):
        if turn > len(result['rows']):
            raise ValueError('Missing reply before a valid stop')
        row = result['rows'][turn-1]
        if row['tokens'] is not None:
            return _decode(tokenizer, row['tokens'])
        count = row['output_tokens']
        if (type(count) is not int or not 1 <= count <= REPLY or type(row['finished']) is not bool
                or (not row['finished'] and count != REPLY)):
            raise ValueError('Invalid redacted reply')
        return dict(output_tokens=count, finished=row['finished'], private_channel=True,
                    tokens=None, answer='')

    if result != _walk(tokenizer, persona, questions, replay):
        raise ValueError('Thread differs from token and history replay')


def sample_thread(model, tokenizer, persona, questions):
    """Match the frozen corpus pilot's first-chat sampling settings and per-turn seeds."""
    import torch
    from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor

    if tokenizer.eos_token_id != 248046 or model.generation_config.repetition_penalty not in (1.0, None):
        raise ValueError('Unexpected tokenizer or generation settings')

    def generate(prompt, turn):
        ids = torch.tensor([prompt], device='cuda:0')
        penalty = RepetitionPenaltyLogitsProcessor(1.08, prompt_ignore_length=len(prompt))
        torch.manual_seed(42 + turn)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            seq = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                 logits_processor=[penalty], do_sample=True, temperature=0.7,
                                 top_p=0.85, top_k=20, max_new_tokens=REPLY,
                                 pad_token_id=tokenizer.pad_token_id,
                                 eos_token_id=tokenizer.eos_token_id, logits_to_keep=1)
        return seq[0, len(prompt):].tolist()

    return run_thread(tokenizer, persona, questions, generate)
