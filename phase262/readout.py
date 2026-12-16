"""Contextual logit corrections. No external memory is accessed by an installed head."""

from collections import Counter
import torch
import torch.nn.functional as F
from engine import Generator


class Actor(Generator):
    def __init__(self, size, context=8192, single=False):
        super().__init__(size, context=context, single=single)
        self.runner = self.llm.llm_engine.model_executor.driver_worker.worker.model_runner
        self.model = self.runner.model
        self.layer = self.model.logits_processor
        self.dim = self.model.config.hidden_size
        self.patch_stats = Counter()
        self.installed = None

    @torch.no_grad()
    def point(self, ids):
        """Read one final hidden state and the actual greedy scores at a forced prefix."""
        assert self.installed is None and len(ids) < self.context
        saved = []

        def trace(mod, args, out):
            assert out.shape[0] == 1 and args[1].shape == (1, self.dim)
            saved.append((args[1][0].float().clone(), out[0].float().clone()))

        handle = self.layer.register_forward_hook(trace)
        try:
            out = self.llm.generate(
                [{"prompt_token_ids": ids}],
                self.params(temperature=0, max_tokens=1),
                use_tqdm=False,
            )
            assert len(saved) == 1 and out[0].prompt_token_ids == ids
            x, scores = saved[0]
            token = out[0].outputs[0].token_ids[0]
            assert scores[token] >= scores.max() - 1e-3
            self.stats.update(probes=1, probed_tokens=len(ids))
            return F.normalize(x, dim=0), scores, int(token)
        finally:
            handle.remove()

    def reset_patch(self):
        if self.installed is not None:
            self.installed.remove()
        self.installed = None

    def apply(self, ids, matrix, cap=3.0):
        """A fitted matrix and vocabulary row ids are the entire persistent policy state."""
        self.reset_patch()
        if matrix is None:
            return
        ids = torch.as_tensor(ids, device="cuda", dtype=torch.long)
        mat = matrix.float().to("cuda").contiguous()
        assert tuple(mat.shape) == (self.dim, len(ids)) and torch.isfinite(mat).all()
        assert len(ids) == ids.unique().numel()
        keep = (mat != 0).any(0)
        ids = ids[keep]
        mat = mat[:, keep].contiguous()
        if not len(ids):
            return

        def hook(mod, args, out):
            h = F.normalize(args[1].float(), dim=1)
            d = (h @ mat).clamp(-cap, cap)
            assert out.shape[0] == len(h)
            self.patch_stats.update(calls=1, positions=len(h))
            return out.index_add_(1, ids, d.to(out.dtype))

        self.installed = self.layer.register_forward_hook(hook)


def sample(m, q, reference, quality, limit=2, stop_first=False):
    """Select disagreement tokens along a teacher-forced answer, including one anchor if possible."""
    prefix = m.encode(q)
    target = m.tok.encode(reference, add_special_tokens=False)
    if not target:
        return []
    # The learner sees the original prompt without any demonstration or scratch fields.
    draft = m.generate([q], min(180, max(22, len(target) + 4)), ["\n"] if stop_first else None)[0]
    own = m.tok.encode(draft, add_special_tokens=False)
    lead = next((i for i, k in enumerate(target) if i >= len(own) or own[i] != k), None)
    indices = [0] if lead is None else sorted(set([0, lead]))
    if limit >= 3 and len(target) > 2:
        indices = sorted(set(indices + [(len(target) + indices[-1]) // 2, len(target) - 1]))[:limit]
    events = []
    for j in indices:
        x, s, neg = m.point(prefix + target[:j])
        pos = target[j]
        events.append(
            dict(
                x=x.cpu(),
                pos=pos,
                neg=neg,
                gap=float(s[neg] - s[pos]),
                quality=float(quality),
                position=j,
            )
        )
    return events
