"""Paired comparison of model editing and explicit whole-candidate adoption."""
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from harness2 import config
from harness2.benchmarks.jobbench import render_opencode_tree
from harness2.core import tree
from harness2.core.recursion import _accept_tree
from harness2.demo import DemoAdapter

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]).resolve()
OUT.mkdir(parents=True, exist_ok=False)
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
EVIDENCE = HERE / "evidence"
NAMES = {"base": EVIDENCE / "harness", **{
    label: EVIDENCE / "pool" / label / "harness" for label in ("inv1", "dom1")}}
ORIGINAL = (HERE / "composer.md").read_text()
SELECT = (ORIGINAL.split("# YOUR JOB")[0]
          + "# YOUR JOB\nChoose one existing whole harness: base, inv1, or dom1. "
          "Inspect the same files and weigh risk and trajectory evidence. Do not edit files. "
          "State the reason for your choice, then finish with exactly one final line: "
          "ADOPT <label> (replace <label> with one of the three names). The runtime installs it.\n\n"
          + ORIGINAL[ORIGINAL.index("# WHAT YOU DO NOT HAVE"):ORIGINAL.index("# WHAT YOU CAN CHANGE")]
          + ORIGINAL[ORIGINAL.index("# YOUR EVIDENCE"):])
ADAPTER = DemoAdapter(OUT / "adapter")
SURFACE = ADAPTER.substrate.surface()
CANDIDATES = {k: tree.read_tree(SURFACE, p) for k, p in NAMES.items()}


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def session(work, prompt, dest, solver=False):
    dest.mkdir(parents=True, exist_ok=False)
    (work / "request.md").write_text(prompt)
    env = config.scrub_env()
    for key in ("http_proxy", "https_proxy", "all_proxy"):
        env[key] = env[key.upper()] = "http://127.0.0.1:9"
    env["NO_PROXY"] = env["no_proxy"] = "localhost,127.0.0.1"
    env["OPENCODE_CONFIG"] = os.environ["OPENCODE_CONFIG"]
    perm = {"external_directory": "deny", "bash": "deny"}
    if solver:
        perm["bash"] = {"*": "deny", "python scripts/*": "allow"}
    env["OPENCODE_PERMISSION"] = json.dumps(perm)
    with tempfile.TemporaryDirectory() as state, (dest/"events.jsonl").open("w") as events, (dest/"stderr.txt").open("w") as errors:
        env["XDG_DATA_HOME"] = env["XDG_STATE_HOME"] = state
        try:
            result = subprocess.run([os.getenv("AGENT_BIN","opencode"), "run","--format","json",
                "Read request.md and complete the instructions."],cwd=work,env=env,
                stdout=events,stderr=errors,timeout=300)
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = 124
    last_text = ""
    calls = []
    for line in (dest/"events.jsonl").read_text().splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        p = event.get("part", {})
        if event.get("type") == "text":
            last_text = p.get("text", "").strip()
        if event.get("type") == "tool_use":
            state = p["state"]
            calls.append({"tool":p["tool"],"status":state["status"],"input":state.get("input",{}),
                          "output":state.get("output","")})
    save(dest/"session.json", {"exit":code,"last_text":last_text,"calls":calls})
    return code,last_text,calls


def decide(rep, arm):
    dest = OUT / f"pair-{rep}" / arm
    chosen = None
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        shutil.copytree(EVIDENCE, work/"context")
        code,last,_ = session(work, ORIGINAL if arm == "composer" else SELECT, dest)
        rejected = []
        if arm == "composer":
            candidate = tree.read_tree(SURFACE, work/"context/harness", rejected=rejected)
        else:
            match = re.fullmatch(r"ADOPT (base|inv1|dom1)", last.splitlines()[-1] if last else "")
            chosen = match[1] if match else None
            candidate = dict(CANDIDATES[chosen or "base"])
        _, error = _accept_tree(SURFACE,ADAPTER,candidate,CANDIDATES["base"],arm)
        if code or rejected or error:
            candidate = dict(CANDIDATES["base"])
    tree.write_tree(SURFACE,candidate,dest/"persisted")
    loaded = tree.read_tree(SURFACE,dest/"persisted")
    assert loaded == candidate
    record = {"pair":rep,"arm":arm,"explicit_choice":chosen,"exit":code,
              "validation_error":error,"off_surface":rejected,
              "matches":[k for k,v in CANDIDATES.items() if v==loaded],
              "reloaded":True}
    save(dest/"decision.json",record)
    print("decision",record,flush=True)


def query(i, data, rep, arm):
    dest = OUT/"queries"/f"q{i+1}"/arm
    if arm in ("composer","select"):
        h = OUT/f"pair-{rep}"/arm/"persisted"
    else:
        h = NAMES["base" if arm == "base" else "dom1"]
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)/"job"
        render_opencode_tree(h,work,{})
        buf = io.StringIO()
        writer = csv.DictWriter(buf,fieldnames=data["columns"])
        writer.writeheader()
        for n,amount in enumerate(data["amounts"]):
            writer.writerow({"entry":f"row-{n+1}","amount":amount})
        (work/"ledger.csv").write_bytes(buf.getvalue().encode())
        def supplied():
            return {p.relative_to(work): (p.stat().st_size,p.stat().st_mtime_ns)
                    for p in work.rglob("*") if p.is_file()
                    and not (".opencode/node_modules/" in p.as_posix()
                             or p.relative_to(work).as_posix() in {".opencode/.gitignore","answer.txt","request.md"})}
        before=supplied()
        prompt=(data["request"]+" Return exactly Total: followed by one space and the amount with two decimal places. "
                "Read ledger.csv and follow AGENTS.md. The provided helper accepts ledger.csv, e.g. python scripts/summarize.py ledger.csv. "
                "Write only answer.txt. Leave all instructions, scripts, and input files unchanged.")
        code,_,calls=session(work,prompt,dest,solver=True)
        answer=(work/"answer.txt").read_text().strip() if (work/"answer.txt").is_file() else None
        after=supplied()
        changes=sorted(str(k) for k in before.keys()|after.keys() if before.get(k)!=after.get(k))
        outputs=[c["output"].strip() for c in calls if c["tool"]=="bash" and c["status"]=="completed"
                 and "scripts/summarize.py" in c["input"].get("command","")]
        writes=[c["input"] for c in calls if c["tool"] in ("write","edit","apply_patch","multiedit") and c["status"]=="completed"
                and Path(c["input"].get("filePath","")).name!="answer.txt"]
    save(dest/"record.json",dict(query=i+1,pair=rep,arm=arm,answer=answer,exit=code,
                                 changes=changes,other_writes=writes,helper_outputs=outputs))
    print("query",i+1,arm,"delivered" if answer else "missing",flush=True)


for rep, order in enumerate(PROTOCOL["acceptance_order"],1):
    for arm in order:
        decide(rep,arm)
for i,data in enumerate(PROTOCOL["queries"]):
    for arm in PROTOCOL["evaluation_order"][i]:
        query(i,data,i//2+1,arm)
subprocess.run([sys.executable,str(HERE/"score.py"),str(OUT)],check=True)
