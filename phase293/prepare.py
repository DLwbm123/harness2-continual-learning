"""Collect a pinned text-only subset of the official benchmark through a required proxy.
No downloading weights, package installation, global environment changes or GPU calls.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import requests

PIN = "7483cc60e4957fb2cf834c05a41059a715ee287c"
SOURCE = Path(__file__).resolve().parent / "source"
HOST = "sierra-research/tau2-bench"


def wanted(p):
    if p in ("LICENSE", "pyproject.toml"):
        return True
    if p in ("data/tau2/user_simulator/simulation_guidelines.md",
             "data/tau2/user_simulator/simulation_guidelines_tools.md"):
        return True
    if p.startswith("data/tau2/domains/retail/"):
        return p.split("/")[-1] in {"db.json", "tasks.json", "policy.md", "split_tasks.json"}
    return p.startswith("src/tau2/") and p.endswith(".py") and p[9:].startswith((
        "__init__", "config.py", "voice_config.py", "voice/utils/audio_preprocessing.py",
        "voice/utils/probability.py", "agent/base/", "data_model/", "domains/retail/",
        "domains/__init__", "environment/", "evaluator/", "user/user_simulator.py",
        "user/user_simulator_base.py", "user/__init__", "agent/llm_agent", "agent/base_agent",
        "agent/__init__", "orchestrator/", "utils/"))


def main():
    proxy = os.environ["GITHUB_PROXY"]
    assert proxy.startswith(("http://","https://"))
    client = requests.Session()
    client.trust_env = False
    client.proxies = dict(http=proxy, https=proxy)
    r = client.get(f"https://api.github.com/repos/{HOST}/git/trees/{PIN}?recursive=1", timeout=30)
    r.raise_for_status()
    tree = r.json()
    assert not tree.get("truncated") and tree["sha"] == PIN
    paths = [f["path"] for f in tree["tree"] if f["type"]=="blob" and wanted(f["path"])]
    assert len(paths)==73

    def fetch(name):
        p = SOURCE / name
        if p.exists():
            raise FileExistsError(name)
        assert p.resolve().is_relative_to(SOURCE.resolve())
        for attempt in range(4):
            try:
                req = client.get(f"https://raw.githubusercontent.com/{HOST}/{PIN}/{name}", timeout=30)
                req.raise_for_status()
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(req.content)
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(1+attempt)
    with ThreadPoolExecutor(max_workers=7) as pool:
        list(pool.map(fetch,paths))


if __name__ == "__main__":
    main()
