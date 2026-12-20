"""Stage a fresh run next to the completed reference run, without copying weights."""
import gzip
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

old = Path("trial303")
here = Path("trial304")
revision = "0499c3ac83fdef8810b907a23894ba91e95eddd8"
max_seconds = 14400


def stage(model):
    os.umask(0o077)
    assert here.resolve().parent == Path.cwd()
    assert (here / "origin").is_file() and not (here / "start").exists()
    assert 0 <= time.time() - int((here / "origin").read_text()) < max_seconds - 300
    assert here.stat().st_dev == Path("/data").stat().st_dev
    assert shutil.disk_usage(here).free > 260_000_000_000
    with tempfile.TemporaryFile(dir=here) as f:
        f.write(b"probe")
        f.flush()
        f.seek(0)
        assert f.read() == b"probe"
    assert json.loads((old / "output/done0.json").read_text())["training"] == 1584
    cfg = json.loads((model / "config.json").read_text())
    assert model.name == revision and cfg["architectures"] == ["Qwen3ForCausalLM"]
    assert cfg["quantization_config"]["bits"] == 4 and cfg["quantization_config"]["quant_method"] == "awq"
    shards = set(json.loads((model / "model.safetensors.index.json").read_text())["weight_map"].values())
    assert len(shards) == 4 and all((model / name).stat().st_size > 0 for name in shards)
    (here / "weights").symlink_to(model.resolve(), target_is_directory=True)
    for name in ("guard.py", "start.sh", "control.py", "run_stage.py"):
        s = (old / name).read_text().replace("trial303", "trial304")
        s = s.replace("72000", str(max_seconds)).replace("50500", "35500")
        if name == "start.sh":
            s = s.replace("EXPECTED_BYTES=4000000000", "EXPECTED_BYTES=2000000000")
        if name == "run_stage.py":
            assert "now+14400" in s and "free>35500" in s
        if name == "guard.py":
            assert "<= 14400" in s
        (here / name).write_text(s)
    # Project the saved solver conversation onto exactly the input used by the previous judge.
    # This file contains no old prediction, replay outcome, verifier or reference action.
    inputs = []
    cohort = json.loads((old / "cohort.json").read_text())
    assert len(cohort) == 9
    for seed in (11, 23, 37):
        for i in range(1, 21):
            for k, row in enumerate(cohort):
                if i > row["train"]:
                    continue
                for arm in ("reasoningbank", "ace"):
                    key = f"learn-{seed}-{k}-{arm}-{i:02d}"
                    src = old / "record" / (key + ".json.gz")
                    with gzip.open(src, "rt") as stream:
                        item = json.load(stream)
                    visible = item["visible"]
                    assert visible[0]["role"] == "user"
                    assert all(v["role"] in ("user", "assistant", "tool") for v in visible)
                    inputs.append([key, visible, item["reason"]])
    assert len(inputs) == len({x[0] for x in inputs}) == 792
    with gzip.open(here / "inputs.gz", "xt", encoding="utf8") as f:
        json.dump(inputs, f, ensure_ascii=False)
    print("staged", len(inputs), "local weights", len(shards), "shards", flush=True)
