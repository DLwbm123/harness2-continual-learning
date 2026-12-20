"""Only the native prompt rendering, model loading and tool parser change."""
import json
import os
from pathlib import Path
import sys

import torch
from model import Policy, device


class Local(Policy):
    def __init__(self):
        sys.executable = "python"
        device()
        assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
        model = Path(__file__).parent / "weights"
        assert "Qwen3-32B-AWQ" in (model / "README.md").read_text()
        from vllm import LLM, SamplingParams
        from vllm.entrypoints.openai.tool_parsers.hermes_tool_parser import Hermes2ProToolParser
        self.llm = LLM(model=str(model), dtype="float16", max_model_len=self.limit,
                       gpu_memory_utilization=.43, kv_cache_memory_bytes=9 * 2**30,
                       max_num_seqs=16, max_num_batched_tokens=4096,
                       enforce_eager=True, enable_prefix_caching=True, enable_chunked_prefill=True,
                       generation_config="vllm", seed=300, disable_log_stats=True)
        self.tok = self.llm.get_tokenizer()
        self.act = SamplingParams(temperature=0, max_tokens=self.cap, stop=["</final>"],
                                  include_stop_str_in_output=True)
        self.parser = Hermes2ProToolParser(self.tok)
        self.schemas = {}
        self.meters = {}
        self.check()

    def render(self, messages, tools=None):
        return self.tok.apply_chat_template(messages, tools=tools, tokenize=True,
                                            add_generation_prompt=True, enable_thinking=False)

    def parse(self, text, menu):
        if "<tool_call>" not in text:
            return [], text
        from vllm.entrypoints.openai.protocol import ChatCompletionRequest
        key = json.dumps(menu, sort_keys=True)
        if key not in self.schemas:
            self.schemas[key] = ChatCompletionRequest(
                model="weights", messages=[dict(role="user", content="task")], tools=menu)
        result = self.parser.extract_tool_calls(text, self.schemas[key])
        calls = []
        for item in result.tool_calls:
            try:
                args = json.loads(item.function.arguments or "{}")
            except (ValueError, TypeError):
                return [], text
            if not isinstance(args, dict):
                return [], text
            calls.append(dict(type="function", function=dict(name=item.function.name, arguments=args)))
        return calls, result.content or ""

    def check(self):
        menu = [dict(type="function", function=dict(name="lookup", description="test",
                parameters=dict(type="object", properties={"n": dict(type="integer")})))]
        msg = [dict(role="user", content="test")]
        text = '<tool_call>\n{"name":"lookup","arguments":{"n":2}}\n</tool_call>'
        calls, _ = self.parse(text, menu)
        assert calls == [dict(type="function", function=dict(name="lookup", arguments=dict(n=2)))]
        msg.extend([dict(role="assistant", content="", tool_calls=calls),
                    dict(role="tool", name="lookup", content="returned")])
        history = self.tok.decode(self.render(msg, menu))
        assert "returned" in history and "<tool_call>" in history
        assert all(self.tok.decode(self.render(msg[:1], opts)).endswith("<think>\n\n</think>\n\n")
                   for opts in (None, menu))
        print("ready", torch.cuda.memory_allocated() // 2**20, "MiB, native parser passed", flush=True)
