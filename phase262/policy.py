"""Evaluation entry points. No scores or numeric rewards go to policy prompts."""

import json, random
from records import scenes, queries
from options import clean, terms


def retrieve(key, entries):
    def score(row):
        w = terms(row[0])
        q = terms(key)
        return len(w & q) / max(1, len(w | q))

    return "\n".join(
        k[:280] + " -> " + s[:440] for k, s in sorted(entries, key=score, reverse=True)[:2]
    )


class Simulation:
    def __init__(self, src, offset=0, n=3):
        from collect import pool, Batch

        self.data = pool()
        self.tasks = sorted(self.data)
        self.batch = Batch(n)
        self.test = {}
        for k, d in self.data.items():
            values = d["dev"].copy()
            random.Random("262/" + k).shuffle(values)
            self.test[k] = values[offset : offset + n]
            assert len(self.test[k]) == n and not set(self.test[k]) & set(d["train"])
        self.library = []
        for k, items in scenes(src).items():
            for i in (0, 1):
                r = [e for e in items if e["shot"] == i]
                if r:
                    self.library.append((r[0]["key"], " ; ".join(e["label"] for e in r)))

    def predict(self, m, task, mode):
        from collect import ask
        from think import plan, parse

        games = self.batch.games([(task, v) for v in self.test[task]])
        memo = [retrieve(g.view["goal"], self.library) if mode == "H" else "" for g in games]
        for j in range(18):
            active = [i for i, g in enumerate(games) if not g.done]
            if not active:
                break
            prompts = [ask(games[i].view, games[i].past, memo[i]) for i in active]
            if mode == "P":
                choices = [parse(s) for s in m.generate([plan(q) for q in prompts], 74, ["\n\n"])]
            else:
                choices = [clean(s) for s in m.generate(prompts, 26, ["\n"])]
            for i, a in zip(active, choices, strict=True):
                games[i].play(a)
        return [
            dict(i=v, metrics=g.measure(), commands=[a for a, _ in g.past])
            for v, g in zip(self.test[task], games)
        ]

    def close(self):
        self.batch.close()


class Databases:
    def __init__(self, src):
        from database import DATA

        self.data = json.loads((DATA / "dev.json").read_text())
        self.tasks = sorted(self.data)
        learn = json.loads((DATA / "learn.json").read_text())
        assert len(self.tasks) == 11
        for t in self.tasks:
            assert len(self.data[t]) == 20
            assert not set(a["i"] for a in self.data[t]) & set(a["i"] for a in learn[t])
        self.library = [(r["key"], r["label"]) for group in queries(src).values() for r in group]

    def predict(self, m, task, mode):
        from database import question, revision, execute, extract

        rows = self.data[task]
        result = []
        for j in range(0, len(rows), 10):
            block = rows[j : j + 10]
            q = [question(task, a) for a in block]
            if mode == "H":
                q = [
                    "Related training examples (may differ):\n"
                    + retrieve(a["q"], self.library)
                    + "\n"
                    + s
                    for a, s in zip(block, q)
                ]
            sql = [extract(s) for s in m.generate(q, 256)]
            if mode == "P":
                prompts = [revision(s, r, execute(task, r)[0]) for s, r in zip(q, sql, strict=True)]
                sql = [extract(s) for s in m.generate(prompts, 256)]
            result.extend(dict(i=a["i"], sql=r) for a, r in zip(block, sql, strict=True))
        return result

    def close(self):
        pass
