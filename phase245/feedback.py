"""Training-only audit. Compare the retrospective weak teacher to the actual frozen actor."""
import json
from collections import Counter
from pathlib import Path


def count(folder):
    import torch
    assert json.loads((folder/'complete.json').read_text())['cfg']['dev'] is False
    assert (folder/'exit1').read_text().strip() == '0'
    table = torch.load(folder/'probes.pt', weights_only=True, map_location='cpu')
    rates = []
    for j in (0, 1):
        task = json.loads((folder/f'bundle{j}.json').read_text())
        owners, called, final, evidence_tags = [], [], [], []
        alternatives = [{a['key']: a['calls'] for a in wave} for wave in task['extras']]
        assert len(alternatives) == 2
        for row in task['paths']:
            for i, actions in enumerate(row['calls']):
                streams = [row['calls']] + [wave[row['key']] for wave in alternatives]
                tags = []
                # Extra attempts contain hindsight advice. Match action histories,
                # but do not treat them as independent evidence of correctness.
                if all(s[:i] == streams[0][:i] for s in streams):
                    tags.append('matched_prefix')
                    if all(s[i] for s in streams):
                        tags.append('three_call')
                        if all(s[i] == actions for s in streams):
                            tags.append('three_same_calls')
                    elif not any(s[i] for s in streams):
                        tags.append('three_wait')
                    else:
                        tags.append('differ')
                evidence_tags.append(tags)
                owners.append(row['key'])
                called.append(bool(actions))
                final.append(i == len(row['calls']) - 1)
        assert owners == task['owners']
        names = ['all', 'calls', 'empty', 'last', 'prior', 'first', 'explicit_exception',
                 'other_calls', 'called_no_next', 'called_next', 'matched_prefix',
                 'three_call', 'three_same_calls', 'three_wait', 'differ']
        groups = {k: Counter(n=0, gate=0, weak=0, executed=0, gate_to_wait=0,
                             wait_to_gate=0, weak_wait_after_call=0) for k in names}
        for i, (prompt, review, act, end) in enumerate(zip(task['X'], task['weak'], called, final, strict=True)):
            gate = table[prompt][4] > 0
            margin = table[review][4]
            yes = margin > 0
            tags = ['all', 'calls' if act else 'empty', 'last' if end else 'prior']
            if i == 0 or owners[i-1] != owners[i]:
                tags.append('first')
            if act:
                evidence = review.rsplit('Evidence recorded after this turn:\n', 1)[1]
                tags.append('explicit_exception' if 'Error during execution:' in evidence else 'other_calls')
                tags.append('called_next' if '\nUser: ' in evidence else 'called_no_next')
            for tag in tags + evidence_tags[i]:
                groups[tag].update(n=1, gate=int(gate), weak=int(yes), executed=int(act),
                                   gate_to_wait=int(gate and not yes),
                                   wait_to_gate=int(not gate and yes),
                                   weak_wait_after_call=int(act and not yes))
        assert groups['matched_prefix']['n'] == sum(groups[k]['n'] for k in ('three_call', 'three_wait', 'differ'))
        rates.append(groups)
    return rates


if __name__ == '__main__':
    print(json.dumps(count(Path('trial256'))))
