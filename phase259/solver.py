"""Contrast a close old memory with a distant one at identical emitted prefixes."""
import torch
import torch.nn.functional as F
from channel import cap_length, with_note, sample_positions
import memory


class Index:
    def __init__(self, m, items):
        self.keys = [x for x, _ in items]
        self.notes = [x for _, x in items]
        assert len(set(self.keys)) == len(items) and len(items) >= 3
        embeddings = memory.embed(m, self.keys)
        self.center = embeddings.mean(dim=0)
        self.keys_v = F.normalize(embeddings-self.center, dim=1)
        self.m = m

    def lookup(self, query, owner=None):
        q = F.normalize(memory.embed(self.m, [query])-self.center, dim=1)
        sims = (q@self.keys_v.T)[0]
        if owner in self.keys:
            sims[self.keys.index(owner)] = -2
        near = int(sims.argmax())
        far = int(sims.argmin())
        if owner in self.keys:
            assert self.keys[near] != owner
        return self.notes[near], self.notes[far]


@torch.no_grad()
def build(m, banks, task, users, limit, scratch):
    import time
    rows = []
    head = m.root.lm_head.weight.detach().float()[:m.root.config.vocab_size]
    assert head.shape[1] == 2048
    start = time.time()
    seen = set()
    for n, (owner, query, prompt, ids) in enumerate(scratch):
        assert owner in users
        if not ids:
            continue
        train = users.index(owner) < limit
        seen.add(owner)
        positions, teach = sample_positions(m.tok, ids)
        related, _ = banks[task].lookup(query, owner)
        near, distant = banks[1-task].lookup(query)
        plain = m.read(prompt, ids, positions)
        teachers = [m.read(with_note(prompt, note), ids, positions) for note in (related, near, distant)]
        mask = torch.as_tensor(teach, device='cuda', dtype=torch.bool)
        u, a, b = [cap_length(t - plain, plain) * mask[:,None] for t in teachers]
        x = F.normalize(plain, dim=1)
        top = (plain@head.T).topk(2, dim=1).indices
        direction = head[top[:,0]] - head[top[:,1]]
        change = (direction*u).sum(1)
        residual = a - b
        other = (direction*residual).sum(1)
        active = (mask & (change*other > 0) & (change.abs() >= .1) &
                  (other.abs() >= .1) & (a.norm(dim=1) > 1.e-8))
        scale = .5 * (change.abs()/other.abs().clamp_min(1.e-12)).clamp_max(1) * active
        move = residual*scale[:,None]
        matched = F.normalize(a, dim=1)*move.norm(dim=1, keepdim=True)
        assert torch.allclose(matched.norm(dim=1), move.norm(dim=1), atol=.0001, rtol=.0001)
        raw_ids = torch.tensor([ids[j] for j in positions], device='cuda')
        rows.append(dict(x=x, norm=plain.norm(dim=1), mask=mask, active=active,
                         redecoded=top[:,0]==raw_ids, current=u, mixed=(u+a)*.5,
                         matched=u+matched, contrast=u+move, train=train,
                         basegap=(direction*plain).sum(1), currentgap=change))
        if (n+1) % 25 == 0 or n==0:
            print('paired',task,n+1,len(scratch),round(time.time()-start,1),flush=True)
    assert seen == set(users)
    result = []
    for train in (True,False):
        batch = [r for r in rows if r['train'] == train]
        assert batch
        merged = {k:torch.cat([r[k] for r in batch]) for k in rows[0] if k!='train'}
        assert all(torch.isfinite(t).all() for t in merged.values())
        merged['turns'] = len(batch)
        result.append(merged)
    return result


def description(r):
    m = r['mask']
    return dict(positions=len(m), turns=r['turns'], semantic=int(m.sum()), supported=int(r['active'].sum()),
                actor_fraction=float(r['redecoded'][m].float().mean()) if m.any() else None,
                teacher_reversals=int((m & ((r['basegap']+r['currentgap'])<0)).sum()),
                ratio=float((r['current'][m].norm(dim=1)/r['norm'][m]).mean()) if m.any() else None)


def probe(matrix, data):
    change = data['x']@matrix.T
    m = data['mask']
    base = data['current']
    baseline = base[m].square().sum().clamp_min(1.e-10)
    return dict(relative_error=float((change[m]-base[m]).square().sum()/baseline) if m.any() else None,
                mean_change=float((change[m].norm(dim=1)/data['norm'][m]).mean()) if m.any() else None,
                mean_control=float((change[~m].norm(dim=1)/data['norm'][~m]).mean()))


@torch.no_grad()
def solve(tables):
    # For the first state only the within-task response enters these statistics.
    def stats(t):
        x = t['x'].double()
        return x.T@x, {key:t[key].double().T@x for key in ('current','mixed','matched','contrast')}

    def fit(cov, targets):
        C = cov.clone()
        C.diagonal().add_(.25)
        M = torch.linalg.solve(C, targets.T).T.float()
        assert torch.isfinite(M).all()
        return M

    data = [stats(t[0]) for t in tables]
    outputs = {}
    for j in (0,1):
        cov, targets = data[j]
        outputs[str(j)+'_first'] = fit(cov, targets['current'])
    cov = data[0][0] + data[1][0]
    outputs['P'] = fit(cov, data[0][1]['current'] + data[1][1]['current'])
    for j in (0,1):
        for key, method in [('mixed','M'),('matched','S'),('contrast','T')]:
            outputs[str(j)+'_'+method] = fit(cov, data[j][1]['current'] + data[1-j][1][key])
    reports = {}
    for name,v in outputs.items():
        reports[name] = dict(norm=float(v.norm()),
            held=[probe(v,table[1]) for table in tables],
            training=[probe(v,table[0]) for table in tables])
    return {k:v.cpu().contiguous() for k,v in outputs.items()}, reports
