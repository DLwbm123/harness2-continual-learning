"""Descriptive training diagnostics. Use P to select matching rounds and parents, never outcomes."""
import json
from pathlib import Path
from schedule import grouped, TRAIN

def compare_starts(z):
    panel = z['groups']
    same = {(n + 1, u['q']):u for n, batch in enumerate(panel['P']) for u in batch}
    assert len(same) == 108
    slices = {
        'prefix':[nr for nr,u in same.items() if u['t']],
        'prefix_outer':[nr for nr,u in same.items() if u['t'] and u['q'] in (1,2,4,6)],
        'open_2_9':[nr for nr,u in same.items() if not u['t'] and 2 <= nr[0] <= 9],
        'last':[nr for nr in same if nr[0] >= 10],
        'last_outer':[nr for nr in same if nr[0] >= 10 and nr[1] in (1,2,4,6)],
    }
    assert len(slices['prefix']) + len(slices['open_2_9']) == 72
    assert not set(slices['prefix']) & set(slices['last'])
    result = {tag:{} for tag in slices}
    for k in TRAIN:
        data = {(n + 1, u['q']):u for n, batch in enumerate(panel[k]) for u in batch}
        assert data.keys() == same.keys()
        for tag, entries in slices.items():
            result[tag][k] = grouped([data[nr] for nr in entries])
    return result

if __name__ == '__main__':
    z = json.loads((Path(__file__).parent / 'recorded/summary.json').read_text())
    print(json.dumps(compare_starts(z), indent=2))
