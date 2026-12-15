"""Opt-in multi-turn LoRA fit. Importing this module never starts training."""
import json
import random

from evaluate_ghost_source_pair import ADAPTER, digest, prompt_tokens, token_digest

CONTEXT = 1536
REPLY = 512


def prepare(tokenizer, rows, encode):
    """Validate full transcripts with the frozen mask encoder, then replay each reply."""
    if not rows or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Expected distinct conversations')
    dialogues = []
    for row in rows:
        messages = row['messages']
        encoded = encode(tokenizer, messages, CONTEXT, row['id'])
        if encoded['dropped']:
            raise ValueError(f"Conversation exceeds {CONTEXT} tokens: {row['id']}")
        turns = []
        indices = [i for i, m in enumerate(messages) if m['role'] == 'assistant']
        if not indices or [s['message_index'] for s in encoded['assistant_spans']] != indices:
            raise ValueError('Missing or duplicated answer')
        for span in encoded['assistant_spans']:
            i = span['message_index']
            target = encoded['labels'][span['start']:span['stop']]
            prefix = prompt_tokens(tokenizer, messages[:i])
            if (not prefix or not 2 <= len(target) <= REPLY or len(prefix)+len(target) > CONTEXT
                    or target[-1] != tokenizer.eos_token_id
                    or target != encoded['input_ids'][span['start']:span['stop']]
                    or tokenizer.decode(target) != messages[i]['content'] + '<|im_end|>'):
                raise ValueError(f"Invalid target or budget: {row['id']} turn {i}")
            turns.append((prefix, target))
        labels = [t for t in encoded['labels'] if t != -100]
        if labels != [t for _, target in turns for t in target] or len(labels) != encoded['supervised_tokens']:
            raise ValueError('Supervised tokens changed')
        dialogues.append((row['id'], turns))
    return dialogues


def plan(dialogues):
    """Bind the order, generation prefixes and supervised tokens before a run."""
    data = list(dialogues)
    random.Random(42).shuffle(data)
    return [dict(id=name, turns=[dict(prefix=token_digest(p), target=token_digest(t),
                                      length=len(p)+len(t), supervised=len(t)) for p, t in turns])
            for name, turns in data]


def shifted_inputs(turns):
    """The final prefix position predicts the first answer token, through EOS."""
    total = sum(len(t) for _, t in turns)
    for prefix, target in turns:
        yield prefix + target[:-1], target, len(target)/total


def fit(model, tokenizer, source, rows, out, expected_plan, lr):
    """One optimizer step per dialogue. Backpropagate each turn separately to bound memory."""
    import torch
    from calibration_pilot import check_loaded
    from training_masks import encode_assistant_example

    if not 0 < lr <= 2e-5 or digest(source) != ADAPTER:
        raise ValueError('Unexpected learning rate or starting adapter')
    data = prepare(tokenizer, rows, encode_assistant_example)
    if plan(data) != expected_plan:
        raise ValueError('Training data differs from the frozen plan')
    by_id = dict(data)
    params = check_loaded(model, source, True)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0)
    scaler = torch.amp.GradScaler('cuda', init_scale=1.)
    model.train()
    with (out/'training.jsonl').open('x') as log:
        for step, item in enumerate(expected_plan, 1):
            optimizer.zero_grad(set_to_none=True)
            loss_value = 0.
            for ids, target, weight in shifted_inputs(by_id[item['id']]):
                x = torch.tensor([ids], device='cuda:0')
                y = torch.tensor(target, device=x.device)
                with torch.autocast('cuda', dtype=torch.float16):
                    logits = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False,
                                   logits_to_keep=len(target)).logits[0]
                    loss = torch.nn.functional.cross_entropy(logits.float(), y) * weight
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite turn loss')
                scaler.scale(loss).backward()
                loss_value += loss.item()
                del logits, loss
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            if norm.item() <= 0 or any(p.grad is None for p in params):
                raise ValueError('Missing adapter gradients')
            scaler.step(optimizer)
            scaler.update()
            if any(optimizer.state[p]['step'].item() != step for p in params):
                raise ValueError('Skipped update')
            log.write(json.dumps(dict(step=step, id=item['id'], loss=loss_value,
                                      norm=norm.item(), lr=lr), allow_nan=False)+'\n')
            log.flush()
    if digest(source) != ADAPTER:
        raise ValueError('Reference changed')
    model.save_pretrained(out/'adapter', safe_serialization=True)
    tokenizer.save_pretrained(out/'adapter')
