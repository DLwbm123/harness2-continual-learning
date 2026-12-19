"""Single offline inference engine and per-request sampling."""
import json
import os
import sys
import time
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
PRIVATE = HERE / "record"
LENGTH = 8192


def write(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def event(name, **fields):
    print(json.dumps(dict(event=name, at=round(time.time(), 2), **fields)), flush=True)


class Device:
    def __init__(self):
        sys.executable = "python"
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "7"
        import torch
        from vllm import LLM, SamplingParams
        assert torch.cuda.device_count() == 1
        actual = str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
        assigned = subprocess.check_output(["nvidia-smi", "-i", "7", "--query-gpu=uuid",
                                            "--format=csv,noheader"], text=True).strip().lower().removeprefix("gpu-")
        assert actual == assigned, (actual, assigned)
        assert "Qwen3-Coder-30B-A3B-Instruct-FP8" in Path("weights/README.md").read_text()
        self.params = SamplingParams
        self.model = LLM(model="weights", dtype="bfloat16", max_model_len=LENGTH,
                         max_num_seqs=24, max_num_batched_tokens=8192,
                         gpu_memory_utilization=.69, enforce_eager=True,
                         enable_prefix_caching=True, enable_chunked_prefill=True,
                         seed=29819, disable_log_stats=True, generation_config="vllm")
        self.tokenizer = self.model.get_tokenizer()
        event("loaded", gpu=7, model="30B-A3B FP8", context=LENGTH)
