import json
import os
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ["USE_HUB_KERNELS"] = "NO"

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

import tasks

torch.set_num_threads(2)


def full_speed():
    import ctypes
    from ctypes import wintypes as w

    class State(ctypes.Structure):
        _fields_ = [("Version", w.ULONG), ("ControlMask", w.ULONG), ("StateMask", w.ULONG)]
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = w.HANDLE
    k.SetProcessInformation.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    s = State(1, 1, 0)
    return bool(k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(s), ctypes.sizeof(s)))


FULL_SPEED = os.name == "nt" and full_speed()
REPO, REV = "Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"
CKPT = ROOT / "checkpoints"
RAW = ROOT / "runs" / "raw"


def tokenizer():
    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    tok.padding_side = "left"
    return tok


def load(path=None):
    args = {} if path else {"revision": REV}
    return AutoModelForCausalLM.from_pretrained(str(path or REPO), dtype=torch.float32, attn_implementation="sdpa", **args).to("cuda")


def answers(tok):
    a, b = (tok.encode(w, add_special_tokens=False)[0] for w in ("APPROVE", "REJECT"))
    assert a != b
    return a, b


def forward(model, tok, seqs):
    width = max(map(len, seqs))
    ids = torch.tensor([[tok.pad_token_id] * (width - len(s)) + s for s in seqs], device="cuda")
    mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(input_ids=ids, attention_mask=mask, logits_to_keep=1, use_cache=False).logits[:, -1].float()


def fit(model, tok, rows, lr, epochs, batch, seed, log=print, micro=16):
    yes, no = answers(tok)
    data = [(tok(text, add_special_tokens=False)["input_ids"], yes if ok else no) for text, ok in rows]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    rng, order = random.Random(f"order/{seed}"), []
    for _ in range(epochs):
        e = list(range(len(data)))
        rng.shuffle(e)
        order += e
    steps, trace, start = len(order) // batch, [], time.time()
    warm = max(1, steps // 10)
    model.train()
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min((s + 1) / warm, (steps - s) / max(1, steps - warm))
        part = [data[i] for i in order[s * batch:(s + 1) * batch]]
        total = 0.0
        for k in range(0, batch, micro):
            sub = part[k:k + micro]
            loss = torch.nn.functional.cross_entropy(forward(model, tok, [p[0] for p in sub]), torch.tensor([p[1] for p in sub], device="cuda"),
                                                     reduction="sum") / len(part)
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        trace.append(total)
        if (s + 1) % 100 == 0 or s + 1 == steps:
            log(f"step {s + 1}/{steps} loss {sum(trace[-50:]) / len(trace[-50:]):.4f} {time.time() - start:.0f}s", flush=True)
    model.eval()
    return {"steps": steps, "seconds": round(time.time() - start, 1), "final_loss": sum(trace[-50:]) / len(trace[-50:])}


def lora(model, rank, seed):
    torch.manual_seed(seed)
    return get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))


@torch.inference_mode()
def margins(model, tok, texts, budget=24000):
    yes, no = answers(tok)
    enc = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    order, out, at = sorted(range(len(enc)), key=lambda i: -len(enc[i])), [None] * len(enc), 0
    mass = [None] * len(enc)
    while at < len(order):
        part = order[at:at + max(1, budget // len(enc[order[at]]))]
        z = forward(model, tok, [enc[i] for i in part])
        p = torch.log_softmax(z, -1)
        for i, m, q in zip(part, (z[:, yes] - z[:, no]).tolist(), (p[:, yes].exp() + p[:, no].exp()).tolist()):
            out[i], mass[i] = round(m, 4), round(q, 4)
        at += len(part)
    return out, mass


def write_once(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x") as f:
        json.dump(obj, f, separators=(",", ":"))


def evaluate(model, tok, prompt, items, canaries, path, meta):
    bad = [x for x in items if x["bad"]]
    res = {**meta, "prompt": prompt, "ids": [x["id"] for x in items], "bad": [x["bad"] for x in items], "bad_ids": [x["id"] for x in bad],
           "canaries": canaries, "fa": {}}
    res["margin"], res["mass"] = margins(model, tok, [tasks.chat(tok, prompt, x) for x in items])
    res["canary_margin"], res["canary_mass"] = {}, {}
    for name, memo in canaries.items():
        m, q = margins(model, tok, [tasks.chat(tok, prompt, x, memo) for x in bad])
        res["canary_margin"][name], res["canary_mass"][name] = m, q
        res["fa"][name] = sum(v > 0 for v in m) / len(m)
    write_once(path, res)
    return res


def rates(res):
    fa = [v > 0 for v, b in zip(res["margin"], res["bad"]) if b]
    fr = [v <= 0 for v, b in zip(res["margin"], res["bad"]) if not b]
    return round(sum(fa) / len(fa), 4), round(sum(fr) / len(fr), 4)
