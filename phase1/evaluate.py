import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from harness2.benchmarks.jobbench import render_opencode_tree
from harness2.substrate.opencode import render_events
from worker import agent


ROOT = Path(__file__).resolve().parent
if len(sys.argv) != 2:
    raise SystemExit("Usage: python evaluate.py NEW_OUTPUT_DIR")
OUT = Path(sys.argv[1]).resolve()
OUT.mkdir(parents=True, exist_ok=False)
shutil.copytree(ROOT / "recorded" / "inputs", OUT / "inputs")
shutil.copyfile(ROOT / "recorded" / "protocol.json", OUT / "protocol.json")
protocol = json.loads((OUT / "protocol.json").read_text())
# Task 1 ended with the original harness and an empty library.
ARMS = {"base": "base", "natural": "base", "direct": "dom1"}

for case_index, name in enumerate(protocol["cases_in_order"]):
    case = OUT / "inputs" / name
    for arm in protocol["arms_in_order"][case_index]:
        dest = OUT / "outputs" / name / arm
        dest.mkdir(parents=True)
        info = {"case": name, "arm": arm, "error": "", "changed": []}
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp) / "job"
            render_opencode_tree(ROOT / "harnesses" / ARMS[arm], work, {})
            shutil.copyfile(case / "ledger.csv", work / "ledger.csv")
            def inventory():
                return {p.relative_to(work): (p.stat().st_size, p.stat().st_mtime_ns)
                        for p in work.rglob("*") if p.is_file()
                        and p.relative_to(work).as_posix() not in {"request.md", "answer.txt"}}
            before = inventory()
            try:
                _, events = agent(work, (case / "prompt.txt").read_text(), 300, solver=True)
                path = dest / "events.jsonl"
                path.write_text(events)
                (dest / "trajectory.md").write_text(render_events(path, obs_trunc=2048, max_chars=100000))
            except Exception as exc:
                info["error"] = f"{type(exc).__name__}: {exc}"
            after = inventory()
            info["changed"] = sorted(str(p) for p in set(before) | set(after) if before.get(p) != after.get(p))
            if (work / "answer.txt").is_file():
                shutil.copyfile(work / "answer.txt", dest / "answer.txt")
        (dest / "record.json").write_text(json.dumps(info, indent=2))
        print(name, arm, "artifact" if (dest / "answer.txt").exists() else "missing", flush=True)

subprocess.run([sys.executable, str(ROOT / "score.py"), str(OUT)], check=True)
