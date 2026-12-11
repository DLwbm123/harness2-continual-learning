"""Run one isolated OpenCode solver with the persisted final program."""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from harness2 import config

def execute(dest,state,packet, *, prepare=None, finish=None):
    dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as temp, tempfile.TemporaryDirectory() as session:
        work=Path(temp)/"job"
        scripts=work/"scripts"
        scripts.mkdir(parents=True)
        shutil.copyfile(Path(__file__).with_name("runtime.py"),scripts/"compute.py")
        (scripts/"policy.json").write_text(json.dumps(state))
        (work/"input.json").write_text(json.dumps(packet))
        (work/"AGENTS.md").write_text("Use the installed program to answer the request. Run python scripts/compute.py. Write its output to answer.txt exactly. Do not edit the installed program or inputs.")
        (work/"request.md").write_text(packet["request"]+" Read AGENTS.md. The request and data are in input.json. Submit answer.txt in Total: 0.00 format.")
        if prepare is not None:
            prepare(work)
        files=[p for p in work.rglob("*") if p.is_file()]
        before={p:(p.stat().st_size,p.stat().st_mtime_ns) for p in files}
        env=config.scrub_env()
        for k in ("http_proxy","https_proxy","all_proxy"):env[k]=env[k.upper()]="http://127.0.0.1:9"
        env["NO_PROXY"]=env["no_proxy"]="localhost,127.0.0.1"
        env["XDG_DATA_HOME"]=env["XDG_STATE_HOME"]=session
        env["OPENCODE_CONFIG"]=os.environ["OPENCODE_CONFIG"]
        env["OPENCODE_PERMISSION"]=json.dumps({"external_directory":"deny","bash":{"*":"deny","python scripts/*":"allow"}})
        with (dest/"events.jsonl").open("w") as out,(dest/"stderr.txt").open("w") as err:
            try:
                p=subprocess.run([os.getenv("AGENT_BIN","opencode"),"run","--format","json","Read request.md and complete the instructions."],
                                 env=env,cwd=work,stdout=out,stderr=err,timeout=200)
                code=p.returncode
            except subprocess.TimeoutExpired:code=124
        changed=any(not p.exists() or (p.stat().st_size,p.stat().st_mtime_ns)!=before[p] for p in files)
        called=False
        for line in (dest/"events.jsonl").read_text().splitlines():
            try:e=json.loads(line)
            except ValueError:continue
            if e.get("type")!="tool_use":continue
            part=e["part"]; status=part["state"]
            if status.get("status")!="completed":continue
            if part["tool"]=="bash" and status.get("input",{}).get("command","").strip()=="python scripts/compute.py":
                called=True
            if part["tool"] in ("write","edit","apply_patch","multiedit") and Path(status.get("input",{}).get("filePath","")).name!="answer.txt":
                changed=True
        answer=work/"answer.txt"
        result = {"answer":answer.read_text().strip() if answer.is_file() else None,"exit":code,"modified":changed,"helper_called":called}
        if finish is not None:
            finish(work, result)
        return result
