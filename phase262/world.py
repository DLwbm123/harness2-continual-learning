"""Text-only interface. The learner has no score, target sequence, or task identifiers."""

from pathlib import Path
import os


def connect():
    import py4j.java_gateway as g
    import scienceworld.scienceworld as sw

    root = Path("trial262").resolve()
    base = root / "lib"
    binary = next(base.glob("jdk4py/**/bin/java"))
    os.environ["PATH"] = str(binary.parent) + os.pathsep + os.environ["PATH"]
    for i, obj in enumerate(
        [next(base.glob("py4j-*/**/py4j*.jar")), base / "scienceworld/scienceworld.jar"]
    ):
        f = root / f"{i}.jar"
        if not f.is_symlink():
            f.symlink_to(obj.relative_to(root))
        assert f.resolve() == obj.resolve()

    def start(**kw):
        assert kw["die_on_exit"]
        return g.launch_gateway(
            classpath="trial262/1.jar",
            jarpath="trial262/0.jar",
            cwd=".",
            die_on_exit=True,
            javaopts=[
                "-XX:-UsePerfData",
                "-XX:ActiveProcessorCount=2",
                "-Xmx1500m",
                "-Duser.home=trial262",
                "-Djava.io.tmpdir=tmp",
            ],
            return_proc=True,
        )

    sw.launch_gateway = start
    return sw.ScienceWorldEnv(envStepLimit=100)


def public(info, obs):
    return dict(
        scene=info["look"].strip(),
        bag=info["inv"].strip(),
        goal=info["taskDesc"].strip(),
        valid=sorted(set(info["valid"])),
        obs=obs.strip(),
    )


def names():
    import scienceworld.constants as c

    return [s["task_name"] for s in c.TASKS]


def inspect_pool(env, numbers):
    table = {}
    for i in numbers:
        name = names()[i]
        env.load(name, 0, "", generateGoldPath=False)
        tr = list(env.get_variations_train())
        dev = list(env.get_variations_dev())
        assert not set(tr) & set(dev)
        assert len(tr) == len(set(tr)) and len(dev) == len(set(dev))
        table[name] = dict(train=sorted(tr), dev=sorted(dev))
    return table


class Game:
    def __init__(self, env, name, v, simplify=""):
        env.load(name, int(v), simplify, generateGoldPath=False)
        obs, info = env.reset()
        self.env = env
        self.view = public(info, obs)
        self.past = []
        self.done = False
        self._marks = []

    def play(self, action):
        assert not self.done
        obs, _, self.done, info = self.env.step(action)
        self.view = public(info, obs)
        self.past.append((action, self.view["obs"]))
        self._marks.append(info["score"])

    def measure(self):
        return dict(
            end=self._marks[-1],
            peak=max(self._marks),
            success=int(self._marks[-1] == 100),
            steps=len(self._marks),
        )
