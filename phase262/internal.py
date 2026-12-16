"""Separate rollout process. Only model parameters survive in adapted policy inputs."""

from pathlib import Path
import torch, json, time
from attention import Student
from sequence import ordering
from policy import Simulation
from evaluate import write


class Diagnostics(Simulation):
    def __init__(self, src):
        super().__init__(src, n=2)
        self.test = {}
        for k, d in self.data.items():
            self.test[k] = d["train"][3:5]
            assert len(self.test[k]) == 2
            assert not set(self.test[k]) & set(d["train"][:3] + d["dev"])


def main():
    root = Path(__file__).parent
    cfg = json.loads((root / "setup.json").read_text())
    trained = Path(f"trial{cfg['training']}")
    assert (trained / "exit1").read_text().strip() == "0"
    meta = json.loads((trained / "complete.json").read_text())
    model = Student()
    env = Diagnostics(Path("trial267"))
    sequences = ordering(env.tasks)
    assert sequences == meta["sequences"]
    out = root / "packs"
    out.mkdir(exist_ok=True)
    start = time.time()
    stats = {}

    def run(k, arm, order=2, source=None, stage=None):
        key = f"{order}_{arm}_{env.tasks.index(k):02d}"
        assert key not in stats
        file = out / (key + ".json")
        if file.exists():
            obj = json.loads(file.read_text())
            assert obj["task"] == k and obj["arm"] == arm and obj["order"] == order
            stats[key] = obj["cost"]
            return
        if source is None:
            model.put()
        else:
            key0 = f"{order}_{stage or arm}_{env.tasks.index(source):02d}"
            state = torch.load(
                trained / "states" / (key0 + ".pt"), map_location="cpu", weights_only=True
            )
            model.put(state)
        initial = model.stats.copy()
        items = env.predict(model, k, arm)
        assert len(items) == 2
        cost = model.stats - initial
        write(file, dict(task=k, arm=arm, order=order, cost=cost, items=items))
        stats[key] = cost
        t = round(time.time() - start, 2)
        write(root / "progress.json", dict(count=len(stats), last=key, seconds=t))
        if len(stats) % 5 == 0 or len(stats) < 3:
            print("packs", len(stats), key, t, model.stats["calls"], flush=True)

    try:
        for k in env.tasks:
            run(k, "F")
            for h in ["I1", "I2"]:
                run(k, h, source=k)
        for o, seq in enumerate(sequences):
            for j, k in enumerate(seq):
                run(k, "D0", o, seq[j - 1] if j else None, "D2")
                for h in ["D1", "S2", "R2", "D2"]:
                    run(k, h, o, k)
            for k in env.tasks:
                for arm in ["S", "R", "D"]:
                    run(k, arm + "e", o, seq[-1], arm + "2")
        for h in ["H", "P", "A"]:
            for k in env.tasks:
                run(k, h)
        assert len(stats) == 22 * len(env.tasks)
        write(
            root / "complete.json",
            dict(
                sequences=sequences,
                stats=model.stats,
                count=len(stats),
                elapsed=time.time() - start,
                peak=int(torch.cuda.max_memory_allocated()),
            ),
        )
        print("complete", len(stats), model.stats, flush=True)
    finally:
        env.close()
