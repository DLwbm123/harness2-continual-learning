"""Independent, CPU-only replay of sealed unassisted evaluation decisions."""
import json
import re
from pathlib import Path


ROOT = Path("data/json_2.1.1/train")
OUT = Path("output")
FAMILIES = "ABCDE"


def replay(env, episode):
    acts, menus, ended = episode["acts"], episode["menus"], episode["ended"]
    observations = episode["obs"]
    if not (all(isinstance(x, list) for x in (acts, menus, observations)) and
            0 < len(acts) == len(menus) == len(observations) <= 50 and isinstance(ended, bool)):
        raise ValueError("bad rollout shape")
    if not ended and len(acts) != 50:
        raise ValueError("short nonterminal rollout")
    state = env.reset()
    for i, (act, recorded) in enumerate(zip(acts, menus)):
        public = re.sub(r"(?i)\*{0,3}\s*you (?:won|lost)[!.]?\s*\*{0,3}", "", state.feedback).strip()
        if public != observations[i]:
            raise ValueError(f"observation mismatch at step {i + 1}")
        live = sorted(state.admissible_commands)
        if live != recorded or act not in live:
            raise ValueError(f"menu or action mismatch at step {i + 1}")
        state, _, done = env.step(act)
        if bool(done) != (ended and i + 1 == len(acts)):
            raise ValueError(f"termination mismatch at step {i + 1}")
    if ended and state.won is None:
        raise ValueError("missing terminal verdict")
    if not ended and state.won:
        raise ValueError("inconsistent nonterminal verdict")
    return int(ended and bool(state.won))


def main():
    if not all(Path(marker).is_file() for marker in ("sealed", "evaluated")):
        raise RuntimeError("learning and evaluation must both be sealed")
    import textworld
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler
    test = json.loads(Path("split.json").read_text())["test"]
    if len(test) != 5 or any(len(group) != 4 for group in test):
        raise ValueError("unexpected panel size")
    if len({name.split("/")[0] for group in test for name in group}) != 20:
        raise ValueError("reused parent in test panel")
    episodes = json.loads((OUT / "eval.json").read_text())
    if (OUT / "entrycontrol/stats.json").exists():
        episodes["control"] = json.loads((OUT / "eval_control.json").read_text())
    if not episodes:
        raise ValueError("empty evaluation")
    scores = {}
    for tag, entries in episodes.items():
        panel = scores[tag] = {}
        for episode in entries:
            f, q = episode["f"], episode["q"]
            if type(f) is not int or f not in range(5) or type(q) is not int or q not in range(4):
                raise ValueError("bad evaluation index")
            row = panel.setdefault(FAMILIES[f], [None] * 4)
            if row[q] is not None:
                raise ValueError("duplicate checkpoint and question")
            path = ROOT / test[f][q]
            if path.name != "game.tw-pddl" or ROOT.resolve() not in path.resolve().parents:
                raise ValueError("bad evaluation path")
            env = textworld.start(str(path), textworld.EnvInfos(won=True, admissible_commands=True),
                                  wrappers=[AlfredDemangler(shuffle=False)])
            try:
                row[q] = replay(env, episode)
            finally:
                env.close()
        print("replayed", tag, len(entries), flush=True)
    tmp = OUT / "score.partial"
    tmp.write_text(json.dumps(scores, separators=(",", ":")))
    tmp.replace(OUT / "score.json")


if __name__ == "__main__":
    main()
