"""Training-only smoke test of the interactive loop."""

from pathlib import Path
import time, json
from engine import Generator
from world import connect, names, inspect_pool, Game
from options import render, clean

run = Path(__file__).parent
model = Generator(4)
envs = []
start = time.time()
while not (Path("trial262") / "runtime.ready").exists() and time.time() - start < 220:
    time.sleep(2)
try:
    ids = [0, 4, 11, 13, 18, 25]
    envs.append(connect())
    bench = inspect_pool(envs[0], [j for j in range(28) if j not in [15, 16, 17]])
    (run / "pool.json").write_text(json.dumps(bench))
    print("pool", len(bench), flush=True)
    for _ in range(len(ids) - 1):
        envs.append(connect())
    trials = [Game(e, names()[i], bench[names()[i]]["train"][0], "easy") for e, i in zip(envs, ids)]
    print(
        "setup", round(time.time() - start, 1), [len(t.view["valid"]) for t in trials], flush=True
    )
    traces = [[] for _ in trials]
    for j in range(16):
        active = [i for i, t in enumerate(trials) if not t.done]
        if not active:
            break
        outs = model.generate([render(trials[i].view, trials[i].past) for i in active], 26, ["\n"])
        for i, s in zip(active, outs, strict=True):
            t = trials[i]
            action = clean(s)
            traces[i].append(
                [action, action in t.view["valid"], t.view["goal"], t.view["scene"][:180]]
            )
            t.play(action)
            traces[i][-1].append(t.view["obs"][:240])
        print("step", j + 1, round(time.time() - start, 1), len(active), flush=True)
    (run / "trace.json").write_text(json.dumps(traces))
    marks = [t.measure() for t in trials]
    (run / "complete.json").write_text(
        json.dumps(dict(stats=model.stats, marks=marks, elapsed=time.time() - start))
    )
    print("complete", marks, model.stats, flush=True)
finally:
    for e in envs:
        e.close()
