"""Build a small, input-only development worker. No formal prediction or answer file."""
from pathlib import Path
import json, sys
from shutil import copyfile

X = Path(__file__).resolve().parent
P = X.parent/'phase245'
R = X.parent/'runs/phase245'
Y = X.parent/'runs/phase259'


def export(n):
    config=json.loads((X/'runs.json').read_text())[str(n)]
    folder=Y/'outgoing'/('trial'+str(int(n)))
    folder.mkdir(exist_ok=False,parents=True,mode=0o700)
    for f in ['model.py','chat.py','memory.py','rollout.py','world.py']:
        copyfile(P/f,folder/f)
    for f in ['solver.py','channel.py']:
        copyfile(X/f,folder/f)
    copyfile(X/('evaluate.py' if config['evaluate'] else 'collect.py'),folder/'experiment.py')
    name = 'development' if config['evaluate'] else 'learn'
    rows = json.loads((R/(name+'_order.json')).read_text())
    if config['evaluate']:
        group = [rows[0]+rows[2], rows[1]+rows[3]]
        assert list(map(len,group))==[16,16]
    else:
        size=4 if config['pilot'] else 50
        group=[row[:size] for row in rows]
    db=json.loads((R/(name+'.json')).read_text())
    subset={k:db[k] for row in group for k in row}
    assert len(subset)==sum(map(len,group))
    assert all(set(v) <= {'question','initial_config','involved_classes','missed_function',
                          'excluded_function'} for v in subset.values())
    for k,v in [('order',group),('inputs',subset),('cfg',config)]:
        (folder/(k+'.json')).write_text(json.dumps(v))
    return folder


def add_banks(folder, source):
    settings = json.loads((folder/'cfg.json').read_text())
    count = 3 if settings['pilot'] else 40
    assert (source/'exit1').read_text().strip()=='0'
    items = [json.loads((source/f'notes{j}.json').read_text())['refined'][:count] for j in range(2)]
    assert [len(r) for r in items] == [count,count]
    (folder/'banks.json').write_text(json.dumps(items))


if __name__=='__main__':
    if len(sys.argv)==2:
        print(export(int(sys.argv[1])))
    else:
        add_banks(Path(sys.argv[1]),Path(sys.argv[2]))
