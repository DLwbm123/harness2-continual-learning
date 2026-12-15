"""Recount acquisition, retention and the second task from public paired outcomes only."""
from pathlib import Path
import json
import math


def transitions(start, end):
    counts = {'kept': 0, 'lost': 0, 'gained': 0, 'neither': 0}
    labels = (('neither', 'gained'), ('lost', 'kept'))
    for a, b in zip(start, end, strict=True):
        assert a in (0, 1) and b in (0, 1)
        counts[labels[a][b]] += 1
    return counts


def summarize(data):
    rows = data['by_group']
    n = data['groups'][0]
    assert n == data['groups'][1] > 0

    def values(name, i):
        group = rows[name][i]
        result = group['success']
        assert len(result) == group['n'] == n and sum(result) == group['ok']
        return result

    report = {}
    for method, published in data['arms'].items():
        if method in ('direct', 'O'):
            continue
        retrieval = method in ('RB', 'RC')
        origin = 'direct' if retrieval else 'O'
        old_initial, old_first, old_final, new_first, new_final = [], [], [], [], []
        orders = []
        for i in range(2):
            first = f'{i}_{method}_first' if retrieval else f'{i}_first'
            final = method if retrieval else f'{i}_{method}'
            zero = values(origin, i)
            then, later = values(first, i), values(final, i)
            before, after = values(first, 1 - i), values(final, 1 - i)
            old_initial.extend(zero)
            old_first.extend(then)
            old_final.extend(later)
            new_first.extend(before)
            new_final.extend(after)
            orders.append(dict(old_start=sum(zero), old_first=sum(then), old_end=sum(later),
                               new_before=sum(before), new_end=sum(after),
                               acquisition=transitions(zero, then), retention=transitions(then, later),
                               adaptation=transitions(before, after)))
        total = len(old_first)
        held = transitions(old_first, old_final)
        # Only errors that reversed previously successful dialogues are repaired here.
        # This is an optimistic arithmetic limit for that intervention alone.
        upper = 100 * held['lost'] / (2 * total)
        jointly = 100 * (sum(old_final) + sum(new_final)) / (2 * total)
        assert math.isclose(jointly, published['ap'], abs_tol=1e-8)
        assert math.isclose(100 * (held['lost'] - held['gained']) / total,
                            published['forgetting'], abs_tol=1e-8)
        assert all(held[k] == published['old_changes'][k] for k in ('lost', 'gained'))
        report[method] = dict(orders=orders, total_old=total,
                              acquisition=transitions(old_initial, old_first),
                              retention=held, adaptation=transitions(new_first, new_final),
                              reversible_ap_points=upper)
    return report


def print_report(data):
    print('Each pair is lost/gained. The last column restores losses only, holding all other outcomes fixed.')
    print('method     initial-to-first     old-to-end    next-before-to-end   possible AP gain (pp)')
    for name, counts in summarize(data).items():
        def pair(key):
            return f"{counts[key]['lost']}/{counts[key]['gained']}"
        print(f"{name:10} {pair('acquisition'):20} {pair('retention'):13} "
              f"{pair('adaptation'):20} {counts['reversible_ap_points']:6.2f}")


if __name__ == '__main__':
    path = Path(__file__).resolve().parent / 'recorded' / 'formal.json'
    print_report(json.loads(path.read_text()))
