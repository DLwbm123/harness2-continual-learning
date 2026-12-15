"""Post-scoring audit of observed calls and gate refusals. No model calls or rescoring."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def missed_after_matched_calls(before, after, expected):
    # Only label a loss when both trajectories had the same actual calls
    # right up to a required turn where the later gate said no.
    for ref, old, new, gate in zip(expected, before['calls'], after['calls'],
                                   after['flags'], strict=True):
        if old != new:
            return bool(ref and old and not gate)
    return False


def audit(development=False):
    import grade
    import score
    if development:
        spec = dict(jobs=[255], dev=True, arms=['P','D','Z','SD','R','U','H','T','V'], external=[])
    else:
        spec = json.loads((ROOT/'assessment.json').read_text())
    result = ROOT/'recorded'/('check.json' if development else 'formal.json')
    scored = json.loads(result.read_text())
    assert scored['development'] == development
    groups, runs = grade.load(**spec)
    assert set(scored['by_group']) == set(runs)
    truth, _ = score.readsplit('development' if development else 'hold')
    metrics = {}
    for name, paths in runs.items():
        row = []
        for g, group in enumerate(groups[:2]):
            counts = dict(required=0, wait=0, veto=0, allowed_empty=0, extra=0,
                          first_veto_required=0, passed_to_failed=0, veto_loss=0,
                          failed_to_passed=0, lost_old=0, old_veto_loss=0)
            for pos, key in enumerate(group):
                y = truth[key][1]
                rec = paths[key]
                passed = scored['by_group'][name][g]['success'][pos]
                direct = scored['by_group']['direct'][g]['success'][pos]
                counts['passed_to_failed'] += int(direct and not passed)
                counts['failed_to_passed'] += int(not direct and passed)
                if direct and not passed:
                    counts['veto_loss'] += int(missed_after_matched_calls(runs['direct'][key], rec, y))
                if name in ('RB', 'RC') or (name.startswith(str(g)+'_') and not name.endswith('first')):
                    snap = f'{g}_{name}_first' if name in ('RB', 'RC') else f'{g}_first'
                    if scored['by_group'][snap][g]['success'][pos] and not passed:
                        counts['lost_old'] += 1
                        counts['old_veto_loss'] += int(missed_after_matched_calls(runs[snap][key], rec, y))
                first = True
                for i, (ref, flag, calls) in enumerate(zip(y, rec['flags'], rec['calls'], strict=True)):
                    assert flag or not calls
                    if ref:
                        counts['required'] += 1
                        counts['veto'] += int(not flag)
                        counts['allowed_empty'] += int(flag and not calls)
                    else:
                        counts['wait'] += 1
                        counts['extra'] += int(bool(calls))
                    if first and not flag:
                        first = False
                        assert rec['calls'][:i] == runs['direct'][key]['calls'][:i]
                        if ref:
                            counts['first_veto_required'] += 1
                            assert not passed
            actual = scored['by_group'][name][g]
            assert counts['veto'] + counts['allowed_empty'] == actual['blank']
            assert counts['extra'] == actual['extra'] and counts['required'] == actual['positives']
            row.append(counts)
        metrics[name] = row
    return metrics


if __name__ == '__main__':
    for split, stem in [(True, 'development'), (False, 'formal')]:
        detail = audit(split)
        (ROOT/'recorded'/(stem + '_actions.json')).write_text(json.dumps(detail, indent=2) + '\n')
