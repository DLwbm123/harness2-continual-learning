import json
import os
import subprocess
import tempfile
from pathlib import Path

from harness2 import config
from harness2.core.proposer import _opencode_stdout


def agent(work, prompt, timeout, *, solver=False):
    # The process reads the full job from disk; its visible arguments are generic.
    (work / "request.md").write_text(prompt)
    env = config.scrub_env()
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env[name] = "http://127.0.0.1:9"
    env["NO_PROXY"] = env["no_proxy"] = "localhost,127.0.0.1"
    env["OPENCODE_CONFIG"] = str(Path(__file__).with_name("agent.json").resolve())
    env["OPENCODE_DISABLE_AUTOUPDATE"] = "1"
    env["OPENCODE_DISABLE_MODELS_FETCH"] = "1"
    env["OPENCODE_DISABLE_DEFAULT_PLUGINS"] = "1"
    env["OPENCODE_DISABLE_LSP_DOWNLOAD"] = "1"
    with tempfile.TemporaryDirectory() as session:
        env["XDG_DATA_HOME"] = session
        env["XDG_STATE_HOME"] = session
        permissions = {"external_directory": "deny", "bash": "deny"}
        if solver:
            permissions["bash"] = {"*": "deny", "python scripts/*": "allow"}
        env["OPENCODE_PERMISSION"] = json.dumps(permissions)
        cmd = ["opencode", "run", "--format", "json", "Read request.md and complete the instructions."]
        proc = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True,
                              timeout=timeout)
    text, error = _opencode_stdout(proc.stdout)
    if proc.returncode or error or not text.strip():
        raise RuntimeError(error or proc.stderr[-1000:] or "Empty model reply")
    return text, proc.stdout
