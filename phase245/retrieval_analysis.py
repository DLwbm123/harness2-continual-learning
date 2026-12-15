"""Additional descriptive comparisons on public, already scored data. No test selection."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent / 'recorded'


def compare(treatment, control):
    assert treatment.shape == control.shape
    delta = (treatment-control).mean(axis=0) * 100
    # Each column is one scenario. Keep the two workflows paired.
    gen = np.random.default_rng(245721104)
    stats = delta[gen.integers(len(delta), size=(10000, len(delta)))].mean(axis=1)
    return dict(delta=float(delta.mean()), ci=np.percentile(stats, [2.5, 97.5]).tolist(),
                gained=int((treatment > control).sum()), lost=int((treatment < control).sum()))


def analyze(data):
    rows = data['by_group']
    out = {}
    for field in ['success', 'strict_success']:
        def paired(name):
            # A is unseen after B has arrived; B is unseen after A has arrived.
            names = ['1_' + name[:-6] + '_first', '0_' + name[:-6] + '_first'] if name.endswith('_early') else [name] * 2
            return np.array([rows[key][j][field] for j, key in enumerate(names)])

        comparisons = {}
        for a, b in [('RC','direct'), ('RB','direct'), ('RC','RB'),
                     ('RC_early','direct'), ('RB_early','direct'),
                     ('RC','RC_early'), ('RB','RB_early')]:
            x, y = paired(a), paired(b)
            s = dict(both=compare(x, y), A=compare(x[:1], y[:1]), B=compare(x[1:], y[1:]))
            if not any(name.endswith('_early') for name in (a, b)):
                s['C'] = compare(*(np.array([rows[name][2][field]]) for name in (a, b)))
            comparisons[a+'-'+b] = s
        out[field] = comparisons
    return out


if __name__ == '__main__':
    report = analyze(json.loads((ROOT/'formal.json').read_text()))
    (ROOT/'retrieval.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    for metric, pairs in report.items():
        for name, result in pairs.items():
            print(metric, name, result['both'])
