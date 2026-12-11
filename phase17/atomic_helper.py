"""Installed as scripts/compute.py in the combined condition."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from core import apply

if __name__=="__main__":
    packet=json.loads(Path("input.json").read_text())
    policy=json.loads(Path(__file__).with_name("policy.json").read_text())
    value="Total: "+apply(policy,packet["request"],packet["rows"])
    with NamedTemporaryFile(mode="w",dir=".",delete=False) as tmp:
        tmp.write(value+"\n")
    Path(tmp.name).replace("answer.txt")
    print(value)
