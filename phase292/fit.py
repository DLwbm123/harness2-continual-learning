"""One shared first subject, then a paired ordinary/online-EWC branch."""

import math
import random
import time
import torch
from peft import LoraConfig, TaskType, get_peft_model


def run(c, model, tok):
    assert (c.REPORT / "done0.json").is_file()
    c.seed(c.SEED)
    cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )
    model = get_peft_model(model, cfg)
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    assert len(params) == 36 * 2 * 2 and all("lora_" in k for k in params)
    assert all(v.dtype == torch.float32 for v in params.values())
    assert all(torch.count_nonzero(v).item() == 0 for k, v in params.items() if "lora_B" in k)
    c.log("training parameters", sum(v.numel() for v in params.values()))
    pad = tok.pad_token_id
    eos = tok.eos_token_id

    def collect(i, name):
        target = c.SAVE / (name + ".json")
        summary = c.REPORT / (name + ".json")
        if target.exists() and summary.exists():
            items = c.read(target)
            assert len(items) == c.read(summary)["accepted"]
            return items
        rows = c.read(c.DATA / f"train{i}.json")
        assert len(rows) == 1000 and all(set(r) == {"x", "y"} for r in rows)
        retained = []
        outcomes = []
        for j in range(0, len(rows), 125):
            part = c.SAVE / f"{name}_{j}.json"
            if not part.exists():
                gen = c.sample(model, tok, rows[j : j + 125], c.SEED + 200_000 + i * 1000 + j)
                picked = []
                flags = []
                for offset, (q, a, r) in enumerate(gen):
                    ok = r["pred"] == rows[j + offset]["y"]
                    flags.append([int(ok), int(r["pred"] < 0), r["length"], int(r["cap"])])
                    if ok:
                        picked.append([q, a + [eos]])
                c.write(part, dict(picked=picked, flags=flags))
            block = c.read(part)
            retained.extend(block["picked"])
            outcomes.extend(block["flags"])
            c.log(name, "sampled", len(outcomes), "retained", len(retained))
        assert len(outcomes) == 1000
        assert sum(x[0] for x in outcomes) == len(retained)
        c.write(target, retained)
        c.write(
            summary,
            dict(
                stage=i + 1,
                accepted=len(retained),
                n=len(rows),
                invalid=sum(x[1] for x in outcomes),
                cap=sum(x[3] for x in outcomes),
                objective_tokens=sum(len(x[1]) for x in retained),
                generated=sum(x[2] for x in outcomes),
                accepted_flags=[x[0] for x in outcomes],
            ),
        )
        return retained

    def tensors(items):
        n = max(len(q) + len(a) for q, a in items)
        ids, mask, labels = [], [], []
        for q, a in items:
            extra = n - len(q) - len(a)
            ids.append(q + a + [pad] * extra)
            mask.append([1] * (n - extra) + [0] * extra)
            labels.append([-100] * len(q) + a + [-100] * extra)
        return dict(
            input_ids=torch.tensor(ids, device=c.DEVICE),
            attention_mask=torch.tensor(mask, device=c.DEVICE),
            labels=torch.tensor(labels, device=c.DEVICE),
            use_cache=False,
        )

    def objective(items):
        return model(**tensors(items)).loss

    def snapshot():
        return {k: v.detach().clone() for k, v in params.items()}

    @torch.no_grad()
    def restore(state):
        assert set(state) == set(params)
        for k, v in params.items():
            v.copy_(state[k])
        model.zero_grad(set_to_none=True)
        model.eval()

    def save(path, data):
        c.guard()
        tmp = path.with_suffix(".part")
        torch.save(data, tmp)
        tmp.replace(path)

    def load(path):
        return torch.load(path, map_location=c.DEVICE, weights_only=True)

    def importance(dataset, stage, old=None):
        assert len(dataset) >= 100
        path = c.SAVE / f"fisher{stage}.pt"
        info = c.REPORT / f"fisher{stage}.json"
        if path.exists() and info.exists():
            return load(path)
        model.eval()
        F = {k: torch.zeros_like(v) for k, v in params.items()}
        examples = random.Random(c.SEED + 3000 + stage).sample(dataset, 100)
        for n, item in enumerate(examples, 1):
            model.zero_grad(set_to_none=True)
            loss = objective([item])
            assert torch.isfinite(loss).item()
            loss.backward()
            with torch.no_grad():
                for k, v in params.items():
                    F[k].addcmul_(v.grad, v.grad, value=0.01)
            if n % 25 == 0:
                c.guard()
                c.log("importance", stage, n)
        model.zero_grad(set_to_none=True)
        current = sum(v.sum() for v in F.values()).item()
        assert 0 < current < math.inf
        if old is not None:
            for k in F:
                F[k].add_(old[k], alpha=0.9)
        total = sum(v.sum() for v in F.values()).item()
        save(path, F)
        c.write(
            info,
            dict(
                n=100,
                stage=stage,
                current_sum=current,
                F_sum=total,
                F_max=max(x.max().item() for x in F.values()),
            ),
        )
        return F

    def train(arm, stage, data, F=None):
        path = c.SAVE / f"{arm}.pt"
        info = c.REPORT / f"fit_{arm}.json"
        if path.exists() and info.exists():
            existing = load(path)
            restore(existing)
            return existing
        assert len(data) > 0
        origin = snapshot()
        model.train()
        c.seed(c.SEED + stage)
        records = data.copy()
        random.Random(c.SEED + stage).shuffle(records)
        opt = torch.optim.AdamW(params.values(), lr=2e-4, weight_decay=0.0)
        losses = []
        penalties = []
        grad_norm = []
        signals = []
        for start in range(0, len(records), 16):
            c.guard()
            opt.zero_grad(set_to_none=True)
            chunk = records[start : start + 16]
            weight = sum(len(a) for _, a in chunk)
            obj = 0.0
            for off in range(0, len(chunk), 4):
                group = chunk[off : off + 4]
                loss = objective(group) * (sum(len(a) for _, a in group) / weight)
                assert torch.isfinite(loss).item()
                loss.backward()
                obj += float(loss.detach())
            ce_norm = torch.nn.utils.clip_grad_norm_(
                list(params.values()), math.inf, error_if_nonfinite=True
            )
            # Add the penalty once per optimizer step, independent of accumulation.
            if F is not None:
                reg = 5000.0 * sum(
                    (F[k] * (p - origin[k]).square()).sum() for k, p in params.items()
                )
                reg.backward()
                penalties.append(reg.item())
                with torch.no_grad():
                    regnorm = (
                        sum(
                            (F[k] * (v - origin[k])).square().sum() for k, v in params.items()
                        ).sqrt()
                        * 10000
                    )
                    signals.append(regnorm.item() / max(ce_norm.item(), 1e-10))
            else:
                penalties.append(0.0)
                signals.append(0.0)
            stepnorm = torch.nn.utils.clip_grad_norm_(
                list(params.values()), 1.0, error_if_nonfinite=True
            ).item()
            opt.step()
            grad_norm.append(stepnorm)
            losses.append(obj)
            if start % 160 == 0 or start + 16 >= len(records):
                c.log(
                    "fit",
                    arm,
                    "step",
                    len(losses),
                    "of",
                    math.ceil(len(data) / 16),
                    "NLL",
                    round(obj, 5),
                    "penalty",
                    format(penalties[-1], ".5g"),
                    "peak_GB",
                    round(torch.cuda.max_memory_allocated() / 1e9, 2),
                )
        model.zero_grad(set_to_none=True)
        model.eval()
        state = snapshot()
        move = sum((state[k] - origin[k]).square().sum() for k in state).sqrt().item()
        assert 0 < move < math.inf and len(losses) == math.ceil(len(data) / 16)
        assert penalties[0] == 0.0
        if F is not None and len(losses) > 1:
            assert max(penalties) > 0
        save(path, state)
        c.write(
            info,
            dict(
                stage=stage,
                examples=len(data),
                steps=len(losses),
                ce=losses,
                penalty=penalties,
                penalty_grad_rel=signals,
                norm=grad_norm,
                move_l2=move,
                tuned_parameters=sum(v.numel() for v in params.values()),
            ),
        )
        return state

    g1 = collect(0, "g1")
    first = train("a", 1, g1)
    c.evaluate(model, tok, "a")
    fa = importance(g1, 1)
    g2 = collect(1, "g2")
    restore(first)
    v2 = train("b", 2, g2)
    c.evaluate(model, tok, "b")
    restore(first)
    e2 = train("be", 2, g2, fa)
    c.evaluate(model, tok, "be")
    fb = importance(g2, 2, fa)
    assert sum((e2[k] - v2[k]).square().sum() for k in e2).item() > 0
    for state, tag, precision in [(v2, "c", None), (e2, "ce", fb)]:
        restore(state)
        last = collect(2, "g3" if precision is None else "g3e")
        train(tag, 3, last, precision)
        c.evaluate(model, tok, tag)
    c.log("all conditions complete")
