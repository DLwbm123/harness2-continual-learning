"""Paired forward passes at native generation positions. Does not use a call/no-call gate."""
from collections import Counter
import re, json, torch
from model import Device, SamplingParams
import torch.nn.functional as F


def with_note(prompt, note):
    messages = json.loads(prompt[0])
    assert messages[0]['role'] == 'system' and messages[-1]['role'] == 'user'
    messages[0]['content'] += '\nExperience from other cases (may not apply): ' + note[:980]
    return json.dumps(messages, ensure_ascii=False), prompt[1]


def cap_length(vectors, original):
    ceiling = original.norm(dim=-1, keepdim=True) * .35
    return vectors * (ceiling / vectors.norm(dim=-1, keepdim=True).clamp_min(1.e-10)).clamp_max(1.)


def sample_positions(tok, ids):
    parts = [tok.decode([t], skip_special_tokens=False,
                        clean_up_tokenization_spaces=False) for t in ids]
    text = ''.join(parts)
    offsets = []
    start = 0
    for part in parts:
        offsets.append((start, start + len(part)))
        start += len(part)
    semantic = set()
    for expression in [r'<function=([^>]+)>', r'<parameter=([^>]+)>(.*?)</parameter>']:
        for match in re.finditer(expression, text, re.S):
            for j in range(1, len(match.groups()) + 1):
                lo, hi = match.span(j)
                spans = [i for i, (u, v) in enumerate(offsets)
                         if i and u < hi and v > lo and text[max(u,lo):min(v,hi)].strip()]
                if spans:
                    semantic.update([spans[0], spans[len(spans)//2], spans[-1]])
    def spread(items, count):
        if len(items) <= count:
            return items
        return [items[(len(items)-1) * i // (count-1)] for i in range(count)]
    labels = {i: True for i in spread(sorted(semantic), 16)}
    controls = [i for i in range(len(ids)) if i not in semantic]
    labels.update({i: False for i in spread(controls, 4)})
    return sorted(labels), [labels[i] for i in sorted(labels)]


class Actor(Device):
    def __init__(self):
        super().__init__()
        self.traces = None
        self.singleton = True
        self.patches = Counter()

    def generate(self, prompts, cap=224):
        self.stats['requested'] += len(prompts)
        keys = list(dict.fromkeys(s for s in prompts if (s, cap) not in self.cache))
        params = SamplingParams(temperature=0, max_tokens=cap)
        for block in self.chunks(keys):
            packs = [[pair] for pair in block] if self.singleton else [block]
            for pack in packs:
                outputs = self.llm.generate([{'prompt_token_ids': row} for _, row in pack],
                                             params, use_tqdm=False)
                for (s, row), resp in zip(pack, outputs, strict=True):
                    assert resp.prompt_token_ids == row
                    o = resp.outputs[0]
                    self.cache[s, cap] = o.text
                    self.stats.update(generated=1, input=len(row), output=len(o.token_ids),
                                      cut=int(o.finish_reason == 'length'))
                    if self.traces is not None:
                        msg = json.loads(s[0])
                        if msg[-1]['role'] == 'user':
                            assert msg[1]['role'] == 'user'
                            self.traces.append((msg[1]['content'], msg[-1]['content'], s, list(o.token_ids)))
        return [self.cache[s, cap] for s in prompts]

    @torch.no_grad()
    def read(self, prompt, ids, positions):
        prefix = self.encode(prompt)
        full = prefix + ids[:positions[-1]]
        assert len(full) < 14336
        index = torch.as_tensor(positions, dtype=torch.long, device='cuda') + (len(prefix)-1)
        state = []

        def capture(layer, inputs, output):
            r = self.runner
            assert len(r.input_batch.req_ids) == 1 and int(r.query_start_loc.np[1]) == len(full)
            assert r.input_ids.gpu[:len(full)].tolist() == full
            state.append(output[0].index_select(0,index).float())

        hook = self.norm.register_forward_hook(capture)
        try:
            out = self.llm.generate([{'prompt_token_ids': full}], SamplingParams(temperature=0, max_tokens=1),
                                    use_tqdm=False)
            assert out[0].prompt_token_ids == full and len(state) == 1
            self.stats.update(reads=1, read_tokens=len(full))
            return state[0]
        finally:
            hook.remove()

    def install(self, matrix):
        assert self.singleton
        self.cache.clear()
        self.patches.clear()
        if matrix is None:
            return None
        mat = matrix.to(device='cuda', dtype=torch.float)
        assert mat.shape == (2048, 2048) and torch.isfinite(mat).all()

        def apply(layer, inputs, output):
            assert len(self.runner.input_batch.req_ids) == 1
            q = int(self.runner.query_start_loc.np[1])
            if q > 1:
                self.patches['untouched_first'] += 1
                return output
            assert q == 1
            z = output[0]
            h = z[:1].float()
            move = F.linear(F.normalize(h, dim=-1), mat)
            z[:1] = (h + cap_length(move, h)).to(z.dtype)
            self.patches['patched_positions'] += 1
            return output

        return self.norm.register_forward_hook(apply)
