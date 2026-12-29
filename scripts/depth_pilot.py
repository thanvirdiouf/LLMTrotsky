"""Local verification of the frozen 12-dialogue continuation."""
import math

from adapter_workflow import reply_lengths


def verify_training(plan, log, memory):
    if len(plan) != 12 or len({p['id'] for p in plan}) != 12 or len(log) != 12:
        raise ValueError('Expected 12 distinct dialogues and one update each')
    for i, (item, row) in enumerate(zip(plan, log), 1):
        if (row['step'] != i or row['id'] != item['id'] or row['lr'] != 2e-5
                or not math.isfinite(row['loss']) or row['loss'] < 0
                or not math.isfinite(row['norm']) or row['norm'] <= 0):
            raise ValueError(f'Invalid depth update {i}')
    if ('T4' not in memory['gpu']
            or not 0 < memory['allocated'] <= memory['reserved'] <= memory['total']
            or not 0 <= memory['free'] <= memory['total']):
        raise ValueError('Invalid T4 training memory report')


def metrics(records):
    """Keep the explicit brevity request in the median and flag every incomplete reply."""
    return dict(reply_lengths(records, 5),
                private=sum(r['private_channel'] for r in records),
                empty=sum(not r['private_channel'] and not r['answer'].strip() for r in records))
