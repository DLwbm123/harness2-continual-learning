"""Fresh-variation validation with macro-averaged tasks and singleton decoding."""

from pathlib import Path
import json, random, time
import torch
from readout import Actor
from policy import Simulation
from boost import wider, groups, install
from evaluate import write


def orders(tasks):
    result = []
    for seed in (627, 826):
        seq = sorted(tasks)
        random.Random(seed).shuffle(seq)
        result.extend([seq, seq[::-1]])
    return result


class Independent(Actor):
    def __init__(self):
        super().__init__(4, single=True)

    def generate(self, prompts, cap, stop=None):
        run = super().generate
        return [run([q], cap, stop)[0] for q in prompts]


class Holdout(Simulation):
    def __init__(self):
        super().__init__(Path("trial267"), n=3)
        original = self.test
        self.test = {}
        for k, d in self.data.items():
            seq = d["dev"].copy()
            random.Random("262/" + k).shuffle(seq)
            assert original[k] == seq[:3]
            keep = seq[3:13]
            assert 2 <= len(keep) <= 10
            assert not set(keep) & set(d["train"] + original[k])
            self.test[k] = keep
        assert sum(map(len, self.test.values())) == 182
        from world import connect

        for _ in range(7):
            self.batch.envs.append(connect())


def main():
    p = Path(__file__).parent
    cfg = json.loads((p / "setup.json").read_text())
    curve = cfg["curve"]
    events = torch.load("trial269/data.pt", map_location="cpu", weights_only=True)
    model = Independent()
    env = Holdout()
    seqs = orders(env.tasks)
    start = time.time()
    out = p / "packs"
    out.mkdir(exist_ok=True)
    progress = {}

    def run(arm, k, state=None, order=4):
        key = f"{order}_{arm}_{env.tasks.index(k):02d}"
        assert key not in progress
        f = out / (key + ".json")
        if f.exists():
            old = json.loads(f.read_text())
            assert old["arm"] == arm and old["task"] == k and old["order"] == order
            progress[key] = old["cost"]
            return
        model.reset_patch()
        if state is not None:
            if arm == "B":
                model.apply(*state, cap=10.0)
            else:
                install(model, state, constant=arm in ("N", "Z"))
        before = model.stats.copy()
        items = env.predict(model, k, arm)
        model.reset_patch()
        assert [a["i"] for a in items] == env.test[k]
        cost = model.stats - before
        write(f, dict(task=k, arm=arm, order=order, items=items, cost=cost))
        progress[key] = cost
        t = round(time.time() - start, 1)
        write(p / "progress.json", dict(count=len(progress), last=key, seconds=t))
        if len(progress) % 4 == 0 or len(progress) < 3:
            print("packs", len(progress), key, t, model.stats["calls"], flush=True)

    def learn(scope, weighted=False, constant=False, shots=2):
        selected = [
            a
            for a in events
            if a["task"] in scope and (a["task"] != scope[-1] or a["shot"] < shots)
        ]
        if constant:
            selected = [dict(a, x=torch.ones(1)) for a in selected]
        return groups(selected, scope, "cuda", weighted)

    try:
        tasks = env.tasks
        if not curve:
            c = learn(tasks)
            n = learn(tasks, constant=True)
            b = wider(events, "cuda")
            for k in tasks:
                run("F", k)
                run("C", k, c)
                run("N", k, n)
                run("B", k, b)
                run("J", k, learn([k]))
                other = [t for t in tasks if t != k]
                run("X", k, learn(other))
                run("Z", k, learn(other, constant=True))
            for o, seq in enumerate(seqs):
                v = learn(seq, True)
                last = learn([seq[-1]])
                for k in tasks:
                    run("V", k, v, o)
                    run("L", k, last, o)
            for arm in ("H", "P", "A"):
                for k in tasks:
                    run(arm, k)
        else:
            for k in tasks:
                run("J1", k, learn([k], shots=1))
            for o, seq in enumerate(seqs):
                for name, weighted in [("C", False), ("V", True)]:
                    prev = None
                    for j, k in enumerate(seq):
                        scope = seq[: j + 1]
                        run(name + "0", k, prev, o)
                        run(name + "1", k, learn(scope, weighted, shots=1), o)
                        prev = learn(scope, weighted)
                        run(name + "2", k, prev, o)
        assert len(progress) == (25 if curve else 18) * len(tasks)
        write(
            p / "complete.json",
            dict(
                sequences=seqs,
                stats=model.stats,
                patch=model.patch_stats,
                count=len(progress),
                elapsed=time.time() - start,
            ),
        )
        print("complete", len(progress), model.stats, flush=True)
    finally:
        model.reset_patch()
        env.close()
