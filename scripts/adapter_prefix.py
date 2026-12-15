"""Check Qwen answer boundaries offline and score fixed targets without generating."""
import json

from evaluate_ghost_source_pair import prompt_tokens, token_digest
from train_ghost_adapter import digest


def aligned_turns(tokenizer, messages, encoded):
    """Replay each assistant turn with its actual chat prefix and only its own labels.

    Pass a completed example from the archived training_masks encoder. Keep
    older answers in history. Never supervise them a second time.
    """
    if encoded['dropped']:
        raise ValueError('Cannot replay dropped example')
    spans = encoded['assistant_spans']
    if [s['message_index'] for s in spans] != [
            i for i, m in enumerate(messages) if m['role'] == 'assistant']:
        raise ValueError('Incomplete assistant spans')
    turns = []
    for span in spans:
        j, start, stop = (span[k] for k in ('message_index', 'start', 'stop'))
        prefix = prompt_tokens(tokenizer, messages[:j])
        target = encoded['labels'][start:stop]
        if (not prefix or target != encoded['input_ids'][start:stop]
                or tokenizer.decode(target) != messages[j]['content'] + '<|im_end|>'):
            raise ValueError('Assistant target mismatch')
        ids = prefix + target
        if len(ids) > 1024:
            raise ValueError('Aligned example exceeds training context')
        turns.append(dict(input_ids=ids, labels=[-100]*len(prefix) + target,
                          attention_mask=[1]*len(ids), supervised_tokens=len(target),
                          original_prefix=encoded['input_ids'][:start]))
    if [x for t in turns for x in t['labels'] if x != -100] != [
            x for x in encoded['labels'] if x != -100]:
        raise ValueError('Supervised tokens changed')
    return turns


def score_inputs(case):
    target = case['target']
    if len(target) < 3 or target[-1] != 248046:
        raise ValueError('Expected a complete target with end token')
    for name in ('plain', 'chat'):
        prefix = case[name]
        if not prefix or len(prefix) + len(target) > 1024:
            raise ValueError('Invalid prefix length')
        # Last N logits predict exactly the N target tokens, including EOS.
        ids = prefix + target[:-1]
        yield dict(case=case['case'], prefix=name, input_sha256=token_digest(ids),
                   target_sha256=token_digest(target)), ids, target


def run(inp, output, *, adapter_sha, loaded):
    import torch
    from evaluate_ghost_source_pair import ADAPTER
    data = json.loads(inp.read_bytes())
    model, _ = loaded
    if adapter_sha != ADAPTER or len(data['cases']) != 5 or model.training:
        raise ValueError('Unexpected inference configuration')
    results = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        for case in data['cases']:
            for meta, ids, target in score_inputs(case):
                x = torch.tensor([ids], device='cuda:0')
                y = torch.tensor(target, device=x.device)
                logits = model(input_ids=x, attention_mask=torch.ones_like(x),
                               use_cache=False, logits_to_keep=len(target)).logits[0].float()
                if logits.shape[0] != len(target) or not torch.isfinite(logits).all():
                    raise ValueError('Invalid logits')
                loss = torch.nn.functional.cross_entropy(logits, y, reduction='none')
                rank = 1 + (logits[0] > logits[0, target[0]]).sum().item()
                results.append(dict(meta, nll=loss.tolist(), first_rank=rank))
    output.mkdir()
    (output/'scores.json').write_text(json.dumps(dict(input=digest(inp), adapter=adapter_sha,
                                                    results=results), allow_nan=False))
