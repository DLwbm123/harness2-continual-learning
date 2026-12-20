"""Assemble the frozen nine-family runtime using assets from the preceding two runs."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

H = Path("trial305")
OLD = Path("trial303")
LOCAL = Path("trial304")


def stage():
    os.umask(0o077)
    assert H.absolute() == H.resolve() and not (H / "start").exists()
    assert H.stat().st_dev == Path("/data").stat().st_dev
    assert shutil.disk_usage(H).free > 260_000_000_000
    assert 0 <= time.time()-int((H / "origin").read_text()) < 72000-300
    assert not (H / "experiment.py").exists()
    with tempfile.TemporaryFile(dir=H) as f:
        f.write(b"probe")
        f.flush()
        f.seek(0)
        assert f.read() == b"probe"
    cohort = json.loads((OLD / "cohort.json").read_text())
    assert [r["level"] for r in cohort] == [0]*3 + [1]*3 + [2]*3
    assert sum(r["train"] for r in cohort) == 132 and all(r["test"] == 5 for r in cohort)
    weights = (LOCAL / "weights").resolve(strict=True)
    assert weights.name == "0499c3ac83fdef8810b907a23894ba91e95eddd8"
    cfg = json.loads((weights / "config.json").read_text())
    assert cfg["quantization_config"]["quant_method"] == "awq"
    assert cfg["quantization_config"]["bits"] == 4
    assert Path("trial302/assets/config.json").is_file()
    for name, target in [("input", OLD/"input"), ("evobench", OLD/"evobench"), ("weights", weights)]:
        assert target.is_dir()
        (H/name).symlink_to(target.resolve(), target_is_directory=True)
    for name in ["cohort.json", "cohort.py", "model.py", "actor.py", "methods.py", "control.py"]:
        shutil.copyfile(OLD / name, H / name)
    shutil.copyfile(LOCAL / "policy.py", H / "policy.py")
    policy = (H / "policy.py").read_text()
    assert "enable_thinking=False" in policy and "kv_cache_memory_bytes=9 * 2**30" in policy
    src = (OLD / "experiment.py").read_text()
    assert src.count("from model import Policy,FrozenEncoder") == 1
    src = src.replace("from model import Policy,FrozenEncoder",
                      "from model import FrozenEncoder\nfrom policy import Local as Policy")
    assert "H=Path(__file__).resolve().parent" in src and "REC=H/'record'" in src
    assert "trial303" not in src and "trial304" not in src
    # Each run defines Trial.score in its own directory and starts with empty state.
    (H / "experiment.py").write_text(src)
    for name in ("start.sh", "guard.py", "run_stage.py"):
        content = (OLD / name).read_text().replace("trial303", "trial305").replace("50500", "35500")
        if name == "run_stage.py":
            assert "now+72000" in content and "free>35500" in content
        if name == "start.sh":
            assert "GPU_INDEX=4 MIN_FREE=35500" in content
        (H / name).write_text(content)
    for path in H.glob("*.py"):
        compile(path.read_bytes(), path.name, "exec")
    print("prepared", len(cohort), "families", flush=True)


if __name__ == "__main__":
    stage()
