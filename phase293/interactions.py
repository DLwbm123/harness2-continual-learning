"""Isolated official worlds, with five blocking simulations serviced by one GPU thread."""
import ast
from concurrent.futures import ThreadPoolExecutor, Future
from queue import Queue, Empty
import json
from collections import Counter
import threading
import time
from types import SimpleNamespace
import re

import binding
from device import PRIVATE, OUT, write, read, unpack, event


def wire(message):
    row = {"role": message.role, "content": message.content or ""}
    if getattr(message, "tool_calls", None):
        row["tool_calls"] = [dict(type="function", function=dict(name=call.name, arguments=call.arguments))
                             for call in message.tool_calls]
    return row


def apply_flow(flow, messages, tools, ctx, ask):
    """Run instructions and optional private operators, then execute one native turn."""
    current = messages[-1]["role"]
    tags = {"always"}
    if current == "tool":
        tags.add("tool_result")
        if re.search(r"(?:^error|[\"]error[\"]\s*:)", messages[-1]["content"], re.I):
            tags.add("tool_error")
    elif current == "user":
        tags.add("first_request" if ctx.calls["agent_response"] == 0 else "follow_up")
    notes = [flow["core"]] if flow["core"] else []
    for i, node in enumerate(flow["nodes"]):
        if node["when"] not in tags:
            continue
        if node["mode"] == "instruction":
            notes.append(node["text"])
        elif i not in ctx.used:
            ctx.used.add(i)
            draft = [dict(role="system", content=messages[0]["content"] +
                          "\nWork privately as an internal adviser. Do not call tools. " +
                          "Give a very brief operational note for the next action. " + node["text"]),
                     dict(role="user", content=json.dumps(messages[1:], ensure_ascii=False))]
            note = ask("adviser", draft, None, .2, 140)
            notes.append("Private advice, subject to policy: " + note)
    if notes:
        messages[0]["content"] += "\n<workflow>\n" + "\n".join(notes) + "\n</workflow>"


def check_judge(raw, n):
    obj = unpack(raw)
    rows = obj["results"]
    assert isinstance(rows, list) and len(rows) == n > 0
    for row in rows:
        assert isinstance(row["reasoning"], str) and isinstance(row["metExpectation"], bool)
        assert isinstance(row["expectedOutcome"], str) and row["expectedOutcome"].strip()
    return json.dumps(obj)


class Runner:
    def __init__(self, engine, groups):
        self.engine = engine
        self.groups = groups
        self.pending = Queue()
        self.local = threading.local()
        (self.get, self.agent, self.user, self.runner, self.grade,
         self.kind) = binding.install(self.generate)
        from tau2.domains.retail.environment import get_tasks
        from vllm.entrypoints.openai.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser
        from vllm.entrypoints.openai.protocol import ChatCompletionToolsParam
        self.parser_cls = Qwen3CoderToolParser
        self.tasks = {t.id:t for t in get_tasks("base")}
        env = self.get()
        self.policy = env.get_policy()
        self.schemas = [x.openai_schema for x in env.get_tools()]
        self.request = SimpleNamespace(tools=[ChatCompletionToolsParam.model_validate(x) for x in self.schemas])
        assert len(self.schemas) == 16 and len(self.tasks) == 114
        self.seen = set()
        self.t0 = time.time()

    def ask(self, role, messages, tools, temp, limit):
        ctx = self.local
        offset = {"agent_response": 0, "user_simulator_response": 100,
                  "nl_assertions_eval": 200, "adviser": 300}[role]
        seed = ctx.seed + offset + ctx.calls[role]
        ctx.calls[role] += 1
        job = dict(role=role, messages=messages, tools=tools, temp=temp, limit=limit, seed=seed)
        result = Future()
        self.pending.put((job, result))
        return result.result(timeout=600)

    def generate(self, *, call_name, messages, tools=None, **kwargs):
        from tau2.data_model.message import AssistantMessage, ToolCall
        ctx = self.local
        chat = [wire(m) for m in messages]
        calls = []
        if call_name == "agent_response":
            assert tools and ctx.stage == "play"
            apply_flow(ctx.flow, chat, self.schemas, ctx, self.ask)
            text = self.ask(call_name, chat, self.schemas, .2, 1024)
            parsed = ctx.parser.extract_tool_calls(text, self.request)
            if parsed.tools_called:
                for i, t in enumerate(parsed.tool_calls):
                    args = json.loads(t.function.arguments)
                    if not isinstance(args, dict):
                        raise ValueError("Malformed tool arguments")
                    calls.append(ToolCall(id=f"call_{ctx.calls[call_name]}_{i}", name=t.function.name,
                                          arguments=args, requestor="assistant"))
                text = parsed.content or None
            elif "<function=" in text or "<tool_call>" in text:
                ctx.malformed += 1
        elif call_name == "user_simulator_response":
            assert not tools and ctx.stage == "play"
            text = self.ask(call_name, chat, None, 0., 512)
        elif call_name == "nl_assertions_eval":
            assert ctx.stage == "score" and not tools
            text = self.ask(call_name, chat, None, 0., 1800)
            try:
                text = check_judge(text, ctx.n_assertions)
            except (ValueError, TypeError, AssertionError, KeyError):
                # Formatting recovery only, never request a better score.
                ctx.judge_retry += 1
                chat[0]["content"] += ("\nReturn valid JSON only. Supply exactly one result per listed "
                                       "outcome, in order. No markdown or comments.")
                text = check_judge(self.ask(call_name, chat, None, 0., 2500), ctx.n_assertions)
        else:
            raise RuntimeError(call_name)
        return AssistantMessage(role="assistant", content=text, tool_calls=calls or None, cost=0.)

    def one(self, state, flow, key):
        from tau2.data_model.simulation import SimulationRun
        folder = PRIVATE / "episodes" / state
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / (key + ".json")
        sealed = folder / (key + ".trace")
        if path.exists():
            return read(path)
        t = self.tasks[key].model_copy(deep=True)
        ctx = self.local
        ctx.stage, ctx.calls, ctx.used, ctx.flow = "play", Counter(), set(), flow
        ctx.seed, ctx.judge_retry, ctx.malformed = 2931700 + int(key)*500, 0, 0
        if not sealed.exists():
            ctx.parser = self.parser_cls(self.engine.tokenizer)
            env = self.get()
            a = self.agent(tools=env.get_tools(), domain_policy=env.get_policy(), llm="local",
                           llm_args=dict(temperature=.2))
            u = self.user(llm="local", instructions=str(t.user_scenario), tools=None,
                          llm_args=dict(temperature=0.))
            q = self.runner(domain="retail", agent=a, user=u, environment=env, task=t,
                            max_steps=40, max_errors=10, seed=ctx.seed)
            sim = q.run()
            write(sealed, dict(result=sim.model_dump(mode="json"), calls=dict(ctx.calls), malformed=ctx.malformed))
        else:
            saved = read(sealed)
            sim = SimulationRun.model_validate(saved["result"])
            ctx.calls, ctx.malformed = Counter(saved["calls"]), saved["malformed"]
        ctx.stage = "score"
        ctx.n_assertions = len(t.evaluation_criteria.nl_assertions or [])
        score = self.grade(sim, t, self.kind.ALL, False, "retail")
        checks = score.nl_assertions or []
        split = {k.value:float(v) for k,v in (score.reward_breakdown or {}).items()}
        terminated = sim.termination_reason.value
        if split:
            assert score.reward in (0.,1.) and "DB" in split
            if "NL_ASSERTION" in split:
                assert len(checks) == ctx.n_assertions
            assert int(score.reward) == int(split["DB"]*split.get("NL_ASSERTION", 1))
        else:
            assert not score.reward
        write(folder / (key + ".judge"), score.model_dump(mode="json"))
        row = dict(id=key, ok=int(score.reward), db=split.get("DB"), nl=split.get("NL_ASSERTION"),
                   assertions=ctx.n_assertions, end=terminated, turns=len(sim.messages),
                   tools=sum(len(getattr(m,"tool_calls",None) or []) for m in sim.messages),
                   errors=sum(bool(getattr(m,"error",False)) for m in sim.messages),
                   malformed=ctx.malformed, calls=dict(ctx.calls), retry=ctx.judge_retry)
        write(path, row)
        return row

    def batch(self, state, flow, ids, label):
        """Durable replay by (immutable workflow, task ID). Test results stay out of optimization."""
        assert ids and len(set(ids)) == len(ids)
        folder = PRIVATE / "episodes" / state
        folder.mkdir(exist_ok=True, parents=True)
        spec = folder / "workflow.spec"
        if spec.exists():
            assert read(spec) == flow
        else:
            write(spec, flow)
        started = time.time()
        event("start", state=state, block=label, n=len(ids))
        pool = ThreadPoolExecutor(max_workers=5)
        fs = [pool.submit(self.one, state, flow, i) for i in ids]
        last = 0
        try:
            while True:
                done = [f for f in fs if f.done()]
                for f in done:
                    if f.exception() is not None:
                        raise f.exception()
                if len(done) >= last+5 or len(done) == len(ids):
                    last = len(done)
                    event("progress", state=state, block=label, done=last, n=len(ids),
                          successes=sum(f.result()["ok"] for f in done), sec=round(time.time()-started,2))
                if len(done) == len(ids):
                    break
                work = []
                try:
                    work.append(self.pending.get(timeout=.12))
                    while len(work) < min(5,len(ids)-len(done)):
                        work.append(self.pending.get(timeout=.035))
                except Empty:
                    pass
                if work:
                    try:
                        values = self.engine.complete([job for job,_ in work])
                    except BaseException as e:
                        for _,future in work:
                            future.set_exception(e)
                        raise
                    for text, (_, future) in zip(values, work):
                        future.set_result(text)
            result = [f.result() for f in fs]
            assert [r["id"] for r in result] == ids
            return result
        finally:
            for f in fs:
                f.cancel()
            while not all(f.done() for f in fs):
                try:
                    _, future = self.pending.get(timeout=.15)
                    future.set_exception(RuntimeError("batch cancelled"))
                except Empty:
                    pass
            pool.shutdown()
