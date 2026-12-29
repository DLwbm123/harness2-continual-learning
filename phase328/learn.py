"""One-step GRPO, selective context removal and bounded self-distillation.

Only read public-reward trajectories. Prompt IDs 'p' and 'm' are context,
never targets. Each y is the aligned student output through its first
executed action. Each optimizer updates at its sampling point just once:
the clipped policy surrogate has unit ratio here and the derivative of
the KL to the starting policy is zero.
"""
import copy
import json
import math
import time
from pathlib import Path

if __name__ == "__main__":
    import devices
import torch
import torch.nn.functional as F
from safetensors.torch import save_file, load_file

TEMP, RATE, MAX_KL = 0.85, 3e-5, 0.02
CFG = dict(peft_type="LORA", r=8, lora_alpha=16, lora_dropout=0.,
           target_modules=["q_proj", "v_proj"], inference_mode=True,
           bias="none", task_type="CAUSAL_LM", base_model_name_or_path="model")


class Projection(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        opts = dict(device=base.weight.device, dtype=torch.float32)
        self.a = torch.nn.Parameter(torch.empty(8, base.in_features, **opts))
        self.b = torch.nn.Parameter(torch.zeros(base.out_features, 8, **opts))
        torch.nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        low = F.linear(x, self.a.to(x.dtype))
        return self.base(x) + 2. * F.linear(low, self.b.to(x.dtype))


def episodes(path):
    by_question = {}
    for ep in json.loads(Path(path).read_text()):
        assert isinstance(ep["q"], int) and 0 <= ep["reward"] <= 1
        for r in ep["rows"]:
            assert r["p"] and r["y"] and max(len(r["p"]), len(r["m"])) + len(r["y"]) <= 20480
        by_question.setdefault(ep["q"], []).append(ep)
    assert by_question
    for group in by_question.values():
        assert len(group) == 4
        rewards = [ep["reward"] for ep in group]
        mean = math.fsum(rewards) / len(group)
        std = math.sqrt(math.fsum((r-mean)**2 for r in rewards) / len(group))
        for ep in group:
            ep["adv"] = (ep["reward"]-mean) / (std+1e-8) if std > 1e-12 else 0.
    return by_question


class Learner:
    def __init__(self, net):
        self.net = net.requires_grad_(False)
        torch.manual_seed(32841)
        self.weights = {}
        layers = self.net.model.layers
        assert len(layers) >= 8
        for i in range(len(layers)-8, len(layers)):
            attn = layers[i].self_attn
            for name in CFG["target_modules"]:
                proj = Projection(getattr(attn, name))
                setattr(attn, name, proj)
                for key, parameter in zip("AB", (proj.a, proj.b)):
                    self.weights[f"base_model.model.model.layers.{i}.self_attn.{name}.lora_{key}.weight"] = parameter
        net.eval()
        self.params = list(self.weights.values())
        self.init = self.snapshot()
        self.device = self.params[0].device

    @torch.no_grad()
    def snapshot(self):
        return {k: v.detach().cpu().clone() for k, v in self.weights.items()}

    @torch.no_grad()
    def reset(self, state):
        values = self.init if state is None else state["params"]
        assert values.keys() == self.weights.keys()
        for name, p in self.weights.items():
            value = values[name]
            assert value.shape == p.shape and torch.isfinite(value).all()
            p.copy_(value)
        opt = torch.optim.AdamW(self.params, lr=RATE, weight_decay=0., foreach=False)
        if state is not None:
            opt.load_state_dict(copy.deepcopy(state["optimizer"]))
        opt.zero_grad(set_to_none=True)
        return opt

    def hidden(self, row, context):
        prompt = row[context] or row["p"]
        ids = torch.tensor([prompt + row["y"][:-1]], dtype=torch.long, device=self.device)
        h = self.net.model(input_ids=ids, use_cache=False).last_hidden_state
        return h[0, len(prompt)-1:]

    def logp(self, h):
        return F.log_softmax(self.net.lm_head(h).float() / TEMP, dim=-1)

    def backward_row(self, row, kind, weight):
        teach = kind == "teach"
        with torch.no_grad():
            teacher = self.hidden(row, "m") if teach else None
            y = torch.tensor(row["y"], device=self.device)
        h = self.hidden(row, "m" if kind == "keep" else "p")
        assert len(h) == len(y)
        # Backpropagate through the transformer once, without materializing a
        # reply-length vocabulary tensor. The vocabulary projection is frozen.
        dh = torch.empty_like(h)
        for start in range(0, len(y), 64):
            sl = slice(start, start+64)
            leaf = h[sl].detach().requires_grad_(True)
            logp = self.logp(leaf)
            if teach:
                with torch.no_grad():
                    ref = self.logp(teacher[sl])
                loss = (ref.exp() * (ref - logp)).sum()
            else:
                loss = -logp.gather(1, y[sl, None]).sum()
            dh[sl] = torch.autograd.grad(loss * weight, leaf)[0]
        h.backward(dh)

    def gradient(self, group, kind):
        self.net.zero_grad(set_to_none=True)
        for ep in group:
            if kind == "teach":
                rows = [r for r in ep["rows"] if r["m"]]
                for r in rows:
                    self.backward_row(r, kind, 1. / (len(group)*len(rows)*len(r["y"])))
            elif ep["adv"]:
                n = sum(len(r["y"]) for r in ep["rows"])
                for r in ep["rows"]:
                    self.backward_row(r, kind, ep["adv"] / (len(group)*n))
        g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                       for p in self.params]).detach()
        self.net.zero_grad(set_to_none=True)
        assert torch.isfinite(g).all()
        return g

    def direction(self, job):
        groups = episodes(job["data"])
        mode = job["mode"]
        assert mode in ("comp", "plain", "guided")
        refs = episodes(job["ref"]) if mode == "comp" else groups
        assert groups.keys() == refs.keys()
        base = torch.zeros_like(torch.nn.utils.parameters_to_vector(self.params).detach())
        aux = torch.zeros_like(base)
        probes, gates = [], []
        tokens = active = taught = 0
        for q, group in sorted(groups.items()):
            probes.extend([r for ep in refs[q] for r in ep["rows"]][:1])
            tokens += sum(len(r["y"]) for ep in group for r in ep["rows"])
            informative = any(ep["adv"] and ep["rows"] for ep in group)
            active += int(informative)
            con = self.gradient(group, "plain")
            count = sum(bool(r["m"]) for ep in group for r in ep["rows"])
            if mode == "comp":
                keep = self.gradient(group, "keep") if count and informative else con
                free = self.gradient(refs[q], "plain") if count and informative else torch.zeros_like(base)
                score = float(free.double().dot((con-keep).double()))
                assert math.isfinite(score)
                gates.append(dict(q=q, score=score, con=score>0, tie=score==0,
                                  contexts=count, informative=informative,
                                  ref_active=any(ep["adv"] and ep["rows"] for ep in refs[q]),
                                  free_norm=float(free.norm()), diff_norm=float((con-keep).norm())))
                base.add_(con if score > 0 else keep)
            else:
                base.add_(con)
                if mode == "guided" and informative and count:
                    taught += count
                    aux.add_(self.gradient(group, "teach"))
        base.div_(len(groups))
        aux.div_(len(groups))
        nr, nm = float(base.norm()), float(aux.norm())
        scale = min(1., .25*nr/(nm+1e-12)) if nm else 0.
        g = base + scale*aux
        norm = float(g.norm())
        assert all(math.isfinite(x) for x in [nr, nm, norm])
        stats = dict(mode=mode, questions=len(groups), active=active, tokens=tokens, gates=gates,
                     norm=norm, rl_norm=nr, teaching=dict(count=taught, scale=scale, norm=nm))
        return g, probes, stats

    @torch.no_grad()
    def probe(self, rows):
        result = []
        for row in rows:
            h = self.hidden(row, "p")
            indices = torch.linspace(0, len(h)-1, steps=min(8, len(h))).long().to(h.device)
            result.append(self.logp(h[indices]).cpu())
        return result

    def prepare(self, job):
        state = None
        if job.get("src"):
            root = Path(job["src"])
            state = torch.load(root/"state.pt", map_location="cpu", weights_only=True)
            saved = load_file(str(root/"adapter_model.safetensors"))
            assert saved.keys() == state["params"].keys()
            assert all(torch.equal(v, state["params"][k].bfloat16()) for k, v in saved.items())
        self.reset(state)
        g, rows, stats = self.direction(job)
        return dict(job=job, state=state, g=g, rows=rows, stats=stats, ref=self.probe(rows))

    def candidate(self, item, fraction):
        opt = self.reset(item["state"])
        before = self.init if item["state"] is None else item["state"]["params"]
        active = item["stats"]["norm"] > 0 and fraction > 0
        if active:
            sizes = [p.numel() for p in self.params]
            for p, x in zip(self.params, item["g"].split(sizes), strict=True):
                p.grad = x.reshape_as(p).clone()
            torch.nn.utils.clip_grad_norm_(self.params, 1., error_if_nonfinite=True)
            opt.param_groups[0]["lr"] = RATE*fraction
            opt.step()
            opt.param_groups[0]["lr"] = RATE
            opt.zero_grad(set_to_none=True)
        after = self.snapshot()
        delta = math.sqrt(sum(float((p-before[k]).square().sum()) for k, p in after.items()))
        assert math.isfinite(delta) and all(torch.isfinite(v).all() for v in after.values())
        changed = sum(not torch.equal(before[k].bfloat16(), v.bfloat16()) for k,v in after.items())
        kl = 0.
        if active:
            old, new = item["ref"], self.probe(item["rows"])
            assert len(old) == len(new) > 0
            kl = sum(float((a.exp()*(a-b)).sum()) for a,b in zip(old,new)) / sum(map(len,old))
            assert math.isfinite(kl) and kl >= -1e-4
        stats = dict(item["stats"], update=active, change_norm=delta, changed_tensors=changed,
                     mean_kl=max(0., kl), probe_tokens=sum(map(len,item["ref"])))
        return dict(params=after, optimizer=opt.state_dict()), stats


def publish(job, state, stats):
    dst = Path(job["dst"])
    temp = dst.with_name(dst.name+".partial")
    temp.mkdir(parents=True, exist_ok=True)
    (temp/"adapter_config.json").write_text(json.dumps(CFG))
    packed = {name: p.bfloat16().contiguous() for name,p in state["params"].items()}
    save_file(packed, str(temp/"adapter_model.safetensors"))
    torch.save(state, temp/"state.pt")
    (temp/"stats.json").write_text(json.dumps(stats, allow_nan=False))
    temp.rename(dst)


def run(model, jobs):
    # A 'pair' field links simultaneous proposals, never sequential stages.
    sets = {}
    for i, job in enumerate(jobs):
        key = ("pair",job["pair"]) if job.get("pair") is not None else ("job",i)
        sets.setdefault(key, []).append(job)
    for batch in sets.values():
        start = time.monotonic()
        if model.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        proposals = [model.prepare(job) for job in batch]
        for step in (1., .5, 0.):
            outputs = [model.candidate(item,step) for item in proposals]
            if all(stats["mean_kl"] <= MAX_KL for _,stats in outputs):
                break
        peak = torch.cuda.max_memory_reserved() if model.device.type == "cuda" else 0
        for job, (state,stats) in zip(batch, outputs, strict=True):
            stats.update(halvings=int(step < 1.), group_rejected=step == 0.,
                         group_seconds=time.monotonic()-start, reserved_mib=round(peak/1048576))
            publish(job,state,stats)
            print("step",stats["active"], stats["tokens"], stats["mean_kl"],stats["update"],flush=True)


def main():
    from transformers import AutoModelForCausalLM
    jobs = json.loads(Path("request.json").read_text())["jobs"]
    # If Sleep inherits the other C lineage, R no longer supplies the
    # predeclared matched ordinary D control. Fit it on exactly the same y3.
    # It has no effect on the three policies or the selection decisions.
    for job in list(jobs):
        if (job["dst"] == "output/entrym3" and job["mode"] == "guided"
                and job["src"] == "output/entrym2"
                and not Path("output/entrycontrol/stats.json").exists()):
            jobs.append(dict(job, mode="plain", dst="output/entrycontrol", pair=None))
    assert jobs and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(.30, 0)
    net = AutoModelForCausalLM.from_pretrained("./model", local_files_only=True,
                    torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0")
    assert net.config.model_type == "qwen3" and net.config.hidden_size == 2560
    run(Learner(net), jobs)


if __name__ == "__main__":
    main()
