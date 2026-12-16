"""Parameter-efficient, answer-only adaptation. No base weights are saved or overwritten."""

import math
import os
from collections import Counter
import torch
from torch import nn
import torch.nn.functional as F
from engine import check


class Residual(nn.Module):
    def __init__(self, layer, rank=8):
        super().__init__()
        self.layer = layer
        self.a = nn.Parameter(
            torch.empty(rank, layer.in_features, device=layer.weight.device, dtype=torch.float32)
        )
        self.b = nn.Parameter(
            torch.zeros(layer.out_features, rank, device=layer.weight.device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = 16 / rank

    def forward(self, x):
        u = self.layer(x)
        v = F.linear(F.linear(x.float(), self.a), self.b)
        return u + (self.scale * v).to(u.dtype)


class Student:
    def __init__(self, stable=True):
        if stable:
            assert not torch.cuda.is_initialized()
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_cudnn_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
            torch.backends.cuda.matmul.allow_tf32 = False
        self.stable = stable
        check()
        from transformers import AutoTokenizer, AutoModelForCausalLM

        torch.manual_seed(262)
        base = "trial247/base"
        self.tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                base, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
            )
            .to("cuda")
            .eval()
        )
        self.model.requires_grad_(False)
        torch.manual_seed(262)
        self.params = []
        for block in self.model.model.layers[-8:]:
            for name in ("q_proj", "v_proj"):
                factor = Residual(getattr(block.self_attn, name))
                setattr(block.self_attn, name, factor)
                self.params.extend((factor.a, factor.b))
        self.initial = self.get()
        assert len(self.params) == 32
        assert all(x.requires_grad for x in self.params)
        assert sum(p.numel() for p in self.params) == sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        self.stop = self.model.generation_config.eos_token_id
        if isinstance(self.stop, int):
            self.stop = [self.stop]
        assert self.tok.eos_token_id in self.stop
        self.stats = Counter()
        print("parameters", sum(p.numel() for p in self.params), "ready", flush=True)

    def get(self):
        return [p.detach().cpu().clone() for p in self.params]

    @torch.no_grad()
    def put(self, state=None):
        for p, src in zip(self.params, state or self.initial, strict=True):
            assert p.shape == src.shape and torch.isfinite(src).all()
            p.copy_(src)

    def reset(self):
        self.put()
        self.optimizer = torch.optim.AdamW(
            self.params,
            lr=0.0002,
            weight_decay=0.0,
            foreach=False if self.stable else None,
            fused=False if self.stable else None,
        )

    def encode(self, q):
        return self.tok.apply_chat_template(
            [dict(role="user", content=q)], tokenize=True, add_generation_prompt=True
        )

    def loss(self, row):
        target = self.tok.encode(row["label"], add_special_tokens=False) + [self.tok.eos_token_id]
        x = torch.tensor([self.encode(row["prompt"]) + target], device="cuda", dtype=torch.long)
        assert 2 <= len(target) <= 60 and x.shape[1] < 8192
        scores = (
            self.model(input_ids=x[:, :-1], use_cache=False, logits_to_keep=len(target))
            .logits[0]
            .float()
        )
        y = x[0, -len(target) :]
        assert scores.shape[0] == len(target)
        return F.cross_entropy(scores, y), scores.argmax(dim=-1) == y

    @torch.no_grad()
    def check_fit(self, rows):
        values = [self.loss(r) for r in rows]
        return dict(
            n=len(rows),
            loss=float(torch.stack([a for a, b in values]).mean()),
            exact=int(torch.stack([b.all() for a, b in values]).sum()),
            first=int(torch.stack([b[0] for a, b in values]).sum()),
        )

    def step(self, a, b, w):
        self.optimizer.zero_grad(set_to_none=True)
        losses = []
        for item, weight in [(a, 1.0), (b, w)]:
            loss, _ = self.loss(item)
            (loss * (weight / (1 + w))).backward()
            losses.append(float(loss.detach()))
        norm = torch.nn.utils.clip_grad_norm_(self.params, 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        assert all(math.isfinite(x) for x in losses)
        return (losses[0] + w * losses[1]) / (1 + w), float(norm)

    @torch.inference_mode()
    def greedy(self, prompt, cap, stop):
        ids = self.encode(prompt)
        assert len(ids) + cap < 8192
        x = torch.tensor([ids], device="cuda", dtype=torch.long)
        past = None
        tokens = []
        text = ""
        for _ in range(cap):
            output = self.model(input_ids=x, past_key_values=past, use_cache=True, logits_to_keep=1)
            past = output.past_key_values
            x = output.logits[:, -1].argmax(-1, keepdim=True)
            new = int(x.item())
            if new in self.stop:
                break
            tokens.append(new)
            text = self.tok.decode(
                tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            if stop and any(key in text for key in stop):
                for key in stop:
                    text = text.split(key)[0]
                break
        self.stats.update(
            calls=1, prefill=len(ids), decoded=len(tokens), cuts=int(len(tokens) == cap)
        )
        return text.strip()

    def generate(self, prompts, cap, stop=None):
        return [self.greedy(q, cap, stop) for q in prompts]
