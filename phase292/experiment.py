"""Single-device self-training study. No evaluation key in this process."""

import json, math, os, random, re, sys, time, subprocess, unicodedata
from pathlib import Path
from importlib import metadata
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SAVE = HERE / "snap"
REPORT = HERE / "report"
WEIGHTS = Path("trial247/base").resolve()
SEED = 29217
DEVICE = "cuda:0"
GEN = dict(
    do_sample=True,
    temperature=0.7,
    top_p=0.9,
    top_k=0,
    max_new_tokens=192,
    repetition_penalty=1.0,
)
PROMPT = (
    "Select the single best answer to this multiple-choice medical exam question. "
    "Give a concise rationale in one or two sentences. End with a separate line "
    "in exactly this format: Answer: X (replace X with A, B, C or D).\n\n"
)
START = time.monotonic()


def log(*msg):
    print(f"{time.monotonic() - START:.1f}s", *msg, flush=True)


def guard():
    assert time.time() + 45 < int((HERE / "deadline").read_text())
    assert (
        HERE.stat().st_dev == Path("/data").stat().st_dev
        and os.statvfs(HERE).f_bavail * os.statvfs(HERE).f_frsize > 250_000_000_000
    )


def write(path, value):
    guard()
    temp = path.with_name(path.name + ".partial")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    )
    temp.replace(path)


def read(path):
    return json.loads(path.read_text())


def seed(n):
    random.seed(n)
    torch.manual_seed(n)
    torch.cuda.manual_seed_all(n)


def answer(s):
    s = unicodedata.normalize("NFKC", s).strip().upper()
    if not s:
        return -1
    last = re.sub(r"[\s*_\x60]", "", s.splitlines()[-1])
    match = re.fullmatch(
        r"(?:(?:FINAL)?ANSWER[:：])?(?:\(([ABCD])\)|\[([ABCD])\]|([ABCD]))[.。]?", last
    )
    return ord(next(x for x in match.groups() if x)) - 65 if match else -1


def encode(tok, row):
    q, *opts = row["x"]
    content = PROMPT + q + "\n" + "\n".join(k + ". " + x for k, x in zip("ABCD", opts))
    return tok.apply_chat_template(
        [dict(role="user", content=content)], tokenize=True, add_generation_prompt=True
    )


def boot():
    guard()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "7" and torch.cuda.device_count() == 1
    wanted = subprocess.check_output(
        ["nvidia-smi", "-i", "7", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    props = torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().replace("gpu-", "") == wanted.lower().replace("gpu-", "")
    seed(SEED)
    log("device confirmed", props.name, props.total_memory)
    versions = {
        k: metadata.version(k)
        for k in ("bitsandbytes", "accelerate", "peft", "torch", "transformers", "numpy")
    }
    log(versions)
    tok = AutoTokenizer.from_pretrained(WEIGHTS, local_files_only=True, padding_side="left")
    conf = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        WEIGHTS,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        quantization_config=conf,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.requires_grad_(False)
    model.eval()
    assert (
        model.is_loaded_in_4bit
        and model.config.hidden_size == 2560
        and model.config.num_hidden_layers == 36
    )
    assert model.model.layers[0].self_attn.q_proj.weight.quant_type == "nf4"
    assert all(p.device.type == "cuda" for p in model.parameters())
    write(
        REPORT / "setup.json",
        dict(
            versions=versions,
            device=props.name,
            seed=SEED,
            layers=36,
            hidden=2560,
            generation=GEN,
            mode="nf4",
            compute="bf16",
            prompt=PROMPT,
        ),
    )
    log(
        "ready",
        round(torch.cuda.memory_allocated() / 1e9, 3),
        "GB",
        tok.pad_token_id,
        tok.eos_token_id,
    )
    return model, tok


@torch.inference_mode()
def sample(model, tok, rows, rng):
    guard()
    model.eval()
    inp = [encode(tok, r) for r in rows]
    assert max(map(len, inp)) < 768
    enc = tok.pad({"input_ids": inp}, padding=True, return_tensors="pt").to(DEVICE)
    stop = sorted(set([tok.eos_token_id, tok.pad_token_id]))
    gen = GenerationConfig(
        **GEN, pad_token_id=tok.pad_token_id, eos_token_id=stop, use_cache=True
    )
    seed(rng)
    res = model.generate(
        input_ids=enc.input_ids, attention_mask=enc.attention_mask, generation_config=gen
    )
    tail = res[:, enc.input_ids.shape[1] :].tolist()
    batch = []
    for idx, t in enumerate(tail):
        end = next((i for i, c in enumerate(t) if c in stop), len(t))
        ids = t[:end]
        text = tok.decode(ids, skip_special_tokens=True)
        batch.append((inp[idx], ids, dict(pred=answer(text), length=len(ids), cap=end == 192)))
    return batch


def evaluate(model, tok, name):
    for i in range(3):
        dst = REPORT / f"{name}_{i}.json"
        if dst.exists():
            assert len(read(dst)) == 320
            continue
        rows = read(DATA / f"eval{i}.json")
        assert len(rows) == 320 and all(set(r) == {"x"} for r in rows)
        pred = []
        for j in range(0, 320, 160):
            generated = sample(model, tok, rows[j : j + 160], SEED + 100_000 + i * 1000 + j)
            pred.extend(x[2] for x in generated)
            log(
                "eval",
                name,
                i,
                len(pred),
                "invalid",
                sum(p["pred"] < 0 for p in pred),
                "cap",
                sum(p["cap"] for p in pred),
                "peak_GB",
                round(torch.cuda.max_memory_allocated() / 1e9, 2),
            )
        write(dst, pred)
    log("evaluation complete", name)


if __name__ == "__main__":
    mode = (HERE / "mode").read_text().strip()
    model, tok = boot()
    if mode == "0":
        evaluate(model, tok, "s0")
    elif mode == "1":
        from fit import run

        run(sys.modules[__name__], model, tok)
    else:
        raise ValueError(mode)
    write(
        REPORT / ("done" + mode + ".json"),
        dict(
            seconds=round(time.monotonic() - START, 2),
            peak_GB=torch.cuda.max_memory_allocated() / 1e9,
            end=time.time(),
        ),
    )
