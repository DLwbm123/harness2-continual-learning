"""Local, deterministic generation. Only one visible CUDA device is permitted."""

import os, sys, time, subprocess
from pathlib import Path
from collections import Counter

os.environ.update(
    VLLM_ENABLE_V1_MULTIPROCESSING="0",
    VLLM_USE_V1="1",
    TOKENIZERS_PARALLELISM="false",
    OMP_NUM_THREADS="4",
)
sys.executable = "python"


def check():
    import torch

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "7" and torch.cuda.device_count() == 1
    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", "7", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    prop = torch.cuda.get_device_properties(0)
    assert str(prop.uuid).lower().replace("gpu-", "") == uuid.lower().replace("gpu-", "")
    print(
        "device confirmed",
        os.environ["CUDA_VISIBLE_DEVICES"],
        prop.name,
        round(prop.total_memory / 2**30, 1),
        flush=True,
    )


class Generator:
    def __init__(self, size, context=8192, slots=12, single=False):
        check()
        from vllm import LLM, SamplingParams

        self.params = SamplingParams
        assert size in (4, 30)
        path = "trial247/base" if size == 4 else "weights"
        self.llm = LLM(
            model=str(Path(path).resolve()),
            dtype="bfloat16",
            max_model_len=context,
            max_num_seqs=1 if single else slots,
            max_num_batched_tokens=max(16384, context),
            gpu_memory_utilization=0.46 if size == 4 else 0.74,
            enforce_eager=True,
            enable_prefix_caching=not single,
            enable_chunked_prefill=not single,
            seed=262,
            disable_log_stats=True,
        )
        self.tok = self.llm.get_tokenizer()
        self.context = context
        self.stats = Counter()
        print("ready", time.time(), size, flush=True)

    def encode(self, s):
        return self.tok.apply_chat_template(
            [{"role": "user", "content": s}], tokenize=True, add_generation_prompt=True
        )

    def generate(self, prompts, cap=32, stop=None):
        if not prompts:
            return []
        requests = []
        for s in prompts:
            ids = self.encode(s)
            if len(ids) + cap > self.context:
                raise ValueError(f"input too long {len(ids)}")
            requests.append({"prompt_token_ids": ids})
        results = self.llm.generate(
            requests, self.params(temperature=0, max_tokens=cap, stop=stop), use_tqdm=False
        )
        output = []
        for q, o in zip(requests, results, strict=True):
            assert q["prompt_token_ids"] == o.prompt_token_ids
            choice = o.outputs[0]
            output.append(choice.text.strip())
            self.stats.update(
                calls=1,
                prefill=len(o.prompt_token_ids),
                decoded=len(choice.token_ids),
                cuts=int(choice.finish_reason == "length"),
            )
        return output
