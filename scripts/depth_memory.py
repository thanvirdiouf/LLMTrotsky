"""Measure one long dialogue on Kaggle without changing any model weights."""
import json
import math
from pathlib import Path


def select(plan):
    """Require one dialogue to cover the longest context and largest target."""
    def peak(row, key):
        return max(t[key] for t in row['turns'])

    item = max(plan, key=lambda r: peak(r, 'length'))
    if peak(item, 'supervised') != max(peak(r, 'supervised') for r in plan):
        raise ValueError('Largest target falls outside the selected dialogue')
    return item


def verify(report, fingerprint, expected):
    if (report['plan'] != fingerprint or report['turns'] != expected
            or report['unchanged'] is not True or report['gradients'] != 496
            or 'T4' not in report['gpu']):
        raise ValueError('Unexpected memory probe identity or coverage')
    if not all(math.isfinite(report[k]) and report[k] > 0 for k in ('loss', 'norm')):
        raise ValueError('Invalid loss or gradients')
    if not (0 < report['moments'] <= report['allocated'] <= report['reserved'] <= report['total']
            and 0 <= report['free'] <= report['total']):
        raise ValueError('Inconsistent CUDA memory counters')


def run(root, fingerprint):
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from calibration_pilot import check_loaded
    from depth_training import prepare, plan, shifted_inputs
    from evaluate_ghost_source_pair import ADAPTER, BASE, REV, digest
    from kbit_preparation import prepare_frozen_quantized_base
    from training_masks import encode_assistant_example

    if digest(root/'probe.json') != fingerprint:
        raise ValueError('Unexpected probe inputs')
    spec = json.loads((root/'probe.json').read_bytes())
    gpu = torch.cuda.get_device_name(0)
    if 'T4' not in gpu:
        raise ValueError('Expected a free T4')
    ref = next(p.parent for p in Path('/kaggle/input').rglob('adapter_model.safetensors')
               if digest(p) == ADAPTER)
    if any(digest(ref/n) != sha for n, sha in spec['reference'].items()):
        raise ValueError('Reference assets changed')
    set_seed(42)
    tok = AutoTokenizer.from_pretrained(ref, local_files_only=True)
    data = prepare(tok, [spec['row']], encode_assistant_example)
    item, = plan(data)
    if item != spec['expected']:
        raise ValueError('Token replay failed')
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    base = AutoModelForCausalLM.from_pretrained(BASE, revision=REV, device_map={'': 0},
        dtype=torch.float16, attn_implementation='sdpa', quantization_config=quant)
    base = prepare_frozen_quantized_base(base, dtype=torch.float16, device=torch.device('cuda:0'),
        prepare_kbit=prepare_model_for_kbit_training, training=True)
    model = PeftModel.from_pretrained(base, ref, is_trainable=True)
    source = ref/'adapter_model.safetensors'
    params = check_loaded(model, source, True)
    model.train()
    torch.cuda.reset_peak_memory_stats(0)
    # Hold two full AdamW moment buffers without running an optimizer.
    buffers = [torch.zeros_like(p) for p in params for _ in range(2)]
    value = 0.
    for ids, target, weight in shifted_inputs(data[0][1]):
        x = torch.tensor([ids], device='cuda:0')
        y = torch.tensor(target, device=x.device)
        with torch.autocast('cuda', dtype=torch.float16):
            logits = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False,
                           logits_to_keep=len(target)).logits[0]
            loss = torch.nn.functional.cross_entropy(logits.float(), y) * weight
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite loss')
        loss.backward()
        value += loss.item()
        del loss, logits
    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info(0)
    result = dict(plan=fingerprint, turns=item, gpu=gpu, loss=value, norm=norm.item(),
                  gradients=sum(p.grad is not None for p in params), total=total, free=free,
                  allocated=torch.cuda.max_memory_allocated(0), reserved=torch.cuda.max_memory_reserved(0),
                  moments=sum(b.numel()*b.element_size() for b in buffers))
    model.zero_grad(set_to_none=True)
    check_loaded(model, source, True)
    result['unchanged'] = digest(source) == ADAPTER
    verify(result, fingerprint, spec['expected'])
    return result
