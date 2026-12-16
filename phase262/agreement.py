"""Denotation consistency from independent proposals. No reference SQL is read."""

from pathlib import Path
from collections import Counter
import re, json, time
import torch
from database import question, execute, extract, schema, DATA
from readout import Actor
from boost import check


def decode(m, prompts, limit=256):
    requests = [dict(prompt_token_ids=m.encode(s)) for s in prompts]
    assert max(len(x["prompt_token_ids"]) for x in requests) + limit < m.context
    results = m.llm.generate(requests, m.params(max_tokens=limit, temperature=0), use_tqdm=False)
    data = []
    for req, r in zip(requests, results, strict=True):
        assert r.prompt_token_ids == req["prompt_token_ids"]
        alt = r.outputs[0]
        ids = list(alt.token_ids)
        while ids and ids[-1] in m.tok.all_special_ids:
            ids.pop()
        data.append((extract(alt.text), ids, alt.finish_reason == "length"))
        m.stats.update(
            calls=1,
            prefill=len(r.prompt_token_ids),
            decoded=len(ids),
            cuts=int(alt.finish_reason == "length"),
        )
    return data


def old_diagnostic(m, task, items, prompts, answers, base, prior, stats):
    for i, row in enumerate(items):
        a = base[task, row["i"]]
        if a["draft"] != a["review"]:
            continue
        diffs = [e for e in prior if e["task"] == task and e["shot"] == i and e["pos"] != e["neg"]]
        if not diffs:
            continue
        alone = decode(
            m,
            [prompts[i]],
            min(180, max(22, len(m.tok.encode(a["review"], add_special_tokens=False)) + 4)),
        )[0]
        target = m.tok.encode(a["review"], add_special_tokens=False)
        stats.update(
            duplicate_cases=1,
            batch_repeats=int(answers[i][0] == a["draft"]),
            singleton_repeats=int(alone[0] == a["draft"]),
        )
        for point in diffs:
            j = point["position"]
            assert point["pos"] == target[j]
            ids = m.encode(prompts[i]) + target[:j]
            _, _, now = m.point(ids)
            stats["old_diffs"] += 1
            stats["prefill_repeats"] += int(now == point["neg"])
            if target[: j + 1] == answers[i][1][: j + 1]:
                stats["raw_prefix_matches"] += 1
                if now != point["pos"]:
                    stats["prefill_diverges_from_match"] += 1
            elif target[: j + 1] != answers[i][1][: j + 1] and answers[i][0] == a["draft"]:
                stats["cleaning_or_tokenization"] += 1
            else:
                stats["different_trajectory"] += 1


def alternatives(k, row):
    direct = question(k, row)
    tables = schema(k).splitlines()
    reverse = direct.replace(schema(k), "\n".join(tables[::-1]))
    return [
        reverse.replace(
            "Write a single read-only SQLite query answering the question.",
            "Write a concise SQLite SELECT for this request. Prefer a minimal query that is faithful to the evidence.",
        ),
        "First identify the entities, requested outputs and required relations silently. Check grouping and aggregates. "
        "Use explicit join conditions when necessary.\n" + direct,
        "Independently check exactly what the user wants returned. Check whether duplicates, nulls, filters or ties matter. "
        "Avoid assumptions that are not in the question.\n" + reverse,
    ]


def canonical(s):
    # Preserve case and spacing in string literals, ignore formatting elsewhere.
    t = re.findall(r"'(?:''|[^'])*'|[a-zA-Z_0-9]+|[^\s]", s.rstrip(" ;\n"))
    return tuple(v if v.startswith("'") else v.lower() for v in t)


def vote(task, candidates):
    # Row sets are scoped to this question. No rows go to a prompt or a saved record.
    results = []
    for q, ids, cut in candidates:
        state, rows = execute(task, q) if not cut else ("cut", None)
        results.append(rows if state == "has rows" else None)
    groups = []
    for i in [1, 2, 3]:
        if not results[i]:
            continue
        if any(i in indexes for indexes in groups):
            continue
        groups.append([j for j in [1, 2, 3] if results[i] == results[j]])
    if not groups:
        return "abstain", None
    lead = max(groups, key=len)
    if len(lead) < 2:
        return "abstain", None
    if results[0] == results[lead[0]]:
        return "anchor", 0
    if results[0] and (len(lead) != 3 or len(set(canonical(candidates[i][0]) for i in lead)) < 2):
        return "abstain", None
    return ("repaired" if not results[0] else "conflict"), min(
        lead, key=lambda i: len(candidates[i][1])
    )


def build(m, task, idx, q, candidates, counts):
    kind, j = vote(task, candidates)
    counts[kind] += 1
    if j is None:
        return None
    draft, orig, cut = candidates[0]
    if not orig or cut:
        return None
    chosen, tgt, _ = candidates[j]
    if j:
        if canonical(draft) == canonical(chosen):
            counts["format"] += 1
            return None
        point = next((n for n, (a, b) in enumerate(zip(orig, tgt)) if a != b), None)
        if point is None or point == 0:
            counts["no_shared_start"] += 1
            return None
        a, b = [m.tok.decode([r[point]]).strip().lower() for r in (orig, tgt)]
        if a == b or not a or not b:
            counts["format"] += 1
            return None
        assert orig[:point] == tgt[:point]
    else:
        point = min(len(orig) - 1, 1)
    xv, score, neg = m.point(m.encode(q) + orig[:point])
    if neg != orig[point]:
        counts["unstable"] += 1
        return None
    pos = tgt[point]
    counts["accepted_edit" if j else "accepted_anchor"] += 1
    return dict(
        task=task,
        shot=idx,
        x=xv.cpu(),
        pos=pos,
        neg=neg,
        gap=float(score[neg] - score[pos]),
        quality=1.0 if j else 0.35,
        position=point,
    )


def main():
    root = Path(__file__).parent
    cfg = json.loads((root / "setup.json").read_text())
    size = cfg["size"]
    m = Actor(size, context=12288)
    train = json.loads((DATA / "learn.json").read_text())
    if size == 30:
        original = [json.loads(l) for l in Path("trial268/bank.jsonl").read_text().splitlines()]
        base = {(r["task"], r["i"]): r for r in original}
        prior = torch.load("trial270/data.pt", map_location="cpu", weights_only=True)
    start = time.time()
    logs = {}
    stats = Counter()
    records = []
    for task, items in train.items():
        prompts = [question(task, row) for row in items]
        direct = decode(m, prompts)
        if size == 30:
            old_diagnostic(m, task, items, prompts, direct, base, prior, stats)
        by_view = list(zip(*[alternatives(task, row) for row in items]))
        views = [decode(m, ps) for ps in by_view]
        counts = Counter()
        for i, q in enumerate(prompts):
            r = build(m, task, i, q, [direct[i]] + [v[i] for v in views], counts)
            if r:
                records.append(r)
        logs[task] = counts
        (root / "progress.json").write_text(json.dumps(logs))
        print("block", len(logs), round(time.time() - start, 1), dict(counts), flush=True)
    torch.save(records, root / "data.pt")
    tests = check(records, sorted(train)) if len(set(a["task"] for a in records)) > 1 else None
    edits = [r for r in records if r["pos"] != r["neg"]]
    coverage = len(set(r["task"] for r in edits))
    eligible = bool(
        len(edits) >= 12
        and coverage >= 5
        and tests
        and max(tests["leave_out"]["R"], tests["leave_out"]["C"]) >= 3
    )
    result = dict(
        diagnostics=logs,
        checks=tests,
        duplicates=stats,
        edits=len(edits),
        coverage=coverage,
        eligible=eligible,
        stats=m.stats,
        elapsed=time.time() - start,
    )
    (root / "complete.json").write_text(json.dumps(result))
    print("complete", len(edits), coverage, eligible, flush=True)
