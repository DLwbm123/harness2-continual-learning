"""Test identical historical programs in ordinary and read-only installations."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
local = (HERE.parent/"phase21").is_dir()
prior = HERE.parent/("phase21" if local else "trial21")
spec = importlib.util.spec_from_file_location("historical", prior/"experiment.py")
historical = importlib.util.module_from_spec(spec)
spec.loader.exec_module(historical)
retention = historical.retention
acquisition = retention.acquisition
delivery = acquisition.delivery
base = historical.base


def readonly(work):
    delivery.combine(work)
    scripts = work/"scripts"
    for path in scripts.iterdir():
        path.chmod(0o444)
    scripts.chmod(0o555)


def check_installation():
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        scripts = work/"scripts"
        scripts.mkdir()
        runtime = Path(delivery.session.__file__).with_name("runtime.py")
        shutil.copyfile(runtime, scripts/"compute.py")
        (scripts/"policy.json").write_text(json.dumps(base.empty("ledger")))
        (work/"input.json").write_text(json.dumps(dict(request="check", rows=[])))
        readonly(work)
        try:
            with (scripts/"compute.py").open("a"):
                pass
        except PermissionError:
            pass
        else:
            raise RuntimeError("Read-only write probe succeeded")
        subprocess.run([sys.executable,"scripts/compute.py"], cwd=work, check=True, capture_output=True)
        if (work/"answer.txt").read_text().strip() != "Total: 0.00":
            raise RuntimeError("Read-only installation failed delivery probe")


def run_study(queries_path, seed_prefix, prepare):
    updates = HERE.parent/("phase19/recorded" if local else "trial19/export")/"updates.jsonl"
    records = {(r["domain"],r["sequence"],r["stage"]):r for r in map(json.loads,updates.read_text().splitlines())}
    assert len(records) == 96
    requests = json.loads(queries_path.read_text())
    calls = base.ROOT/"calls.jsonl"
    cache = {r["prompt"]:r["reply"] for r in map(json.loads,calls.read_text().splitlines())} if calls.exists() else {}
    for seq in range(80,88):
        for domain, queries in requests.items():
            bank = historical.libraries(domain,seq,records)["whole"]
            banks = {arm:bank for arm in prepare}
            for task in base.ORDERS[seq%4]:
                packet = retention.make_packet(domain,seq,task,queries[task],seed_prefix=seed_prefix)
                acquisition.measure_pair(domain,seq,task,packet,banks,cache,base.ROOT,
                                         f"{seed_prefix}/{domain}/{seq}/{task}",preparations=prepare)
                folder = base.ROOT/domain/str(seq)
                pair = [base.get(folder/f"{task}-{arm}"/"outcome.json") for arm in prepare]
                assert pair[0]["selected"] == pair[1]["selected"] and pair[0]["action"] == pair[1]["action"]
            print("completed",domain,seq,flush=True)
        if seq == 80:
            first = [base.get(p) for p in base.ROOT.glob("*/80/*/outcome.json")]
            if len(first) != 24 or not any(r["receipts"] for r in first):
                raise RuntimeError("Initial pairs incomplete or no direct receipts")
    base.save(base.ROOT/"complete.json",dict(pairs=96,sessions=192))


def main():
    check_installation()
    print("Installation probe passed",flush=True)
    run_study(HERE/"queries.json", "22", {"ordinary":delivery.combine,"readonly":readonly})


if __name__ == "__main__":
    main()
