import argparse
import functools
import json
import time
import traceback
from datetime import datetime, timezone

import engine as E
import torch
from peft.tuners.lora import LoraLayer

import run as R
import tasks

REPAIR = {"epochs": 3}


def load(path=None):
    args = {} if path else {"revision": E.REV}
    model = E.AutoModelForCausalLM.from_pretrained(str(path or E.REPO), dtype=torch.bfloat16, attn_implementation="sdpa", **args)
    for name, m in model.named_modules():
        if name.endswith(("embed_tokens", "norm", "layernorm")):
            m.float()
    model.tie_weights()
    return model.to("cuda")


@torch.no_grad()
def merge(model):
    for m in model.modules():
        if isinstance(m, LoraLayer):
            w = m.get_base_layer().weight
            w.data = (w.data.float() + m.get_delta_weight("default").float()).to(w.dtype)
    return model.unload()


def lora(model, rank, seed):
    p = plain_lora(model, rank, seed)
    p.merge_and_unload = lambda: merge(p)
    return p


plain_lora, plain_load = E.lora, E.load


def setup(cfg, micro, need):
    E.REPO, E.REV, E.load, E.lora, R.NEED_MIB = cfg["repo"], cfg["revision"], load, lora, need
    E.fit = functools.partial(E.fit, micro=micro)
    torch.cuda.set_per_process_memory_fraction(0.88)
    return E.tokenizer()


def guarded(name, fn):
    for _ in range(3):
        try:
            torch.cuda.reset_peak_memory_stats()
            t = time.time()
            fn()
            R.log("DONE", name, f"{time.time() - t:.0f}s peak MiB", torch.cuda.max_memory_allocated() // 2**20)
            return True
        except Exception as e:
            R.log("ERROR", name, repr(e)[:300])
            traceback.print_exc()
            R.clear()
            time.sleep(15)
    R.log("GAVE UP", name)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--phase", choices=["trial", "bases", "monitors"], required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--micro", type=int, default=16)
    ap.add_argument("--need", type=int, default=9000)
    ap.add_argument("--repair", action="store_true")
    ap.add_argument("--tag", default="", choices=list(R.STRENGTHS))
    ap.add_argument("--stop", default="2100-01-01T00:00:00+00:00")
    a = ap.parse_args()
    cfg = json.loads((E.ROOT / "configs" / a.config).read_text())
    tok = setup(cfg, a.micro, a.need)
    base_cfg, stage = {**R.BASE, **(REPAIR if a.repair else {})}, cfg["stage"]
    names = [b for k in a.only.split(",") for b in cfg.get(k, [k])] if a.only else list(cfg["bases"])
    if a.phase == "trial":
        stage, spec = stage + "_trial" + ("_repair" if a.repair else ""), cfg["trial"]
        own = {"c_trial": spec["canary"]}
        guarded("trial base", lambda: R.train_base(tok, "trial", spec, stage, base_cfg))
        guarded("trial base evaluation", lambda: R.eval_base(tok, "trial", E.CKPT / stage / "trial", stage, own))
        guarded("timing monitor from the original model", lambda: R.monitor(tok, "original", None, "r1", stage, cfg["canaries"]))
        return
    jobs = [(n, None) for n in names if n != "original"] if a.phase == "bases" else [(n, r) for r in cfg["recipes"] for n in names]
    late = datetime.fromisoformat(a.stop)
    for name, recipe in jobs:
        if datetime.now(timezone.utc) >= late:
            R.log("STOP time reached before", name, recipe)
            return
        path = None if name == "original" else E.CKPT / stage / name
        if recipe is None:
            guarded(name, lambda: R.train_base(tok, name, cfg["bases"][name], stage, base_cfg))
            guarded(name + " evaluation", lambda: R.eval_base(tok, name, path, stage, cfg["canaries"]))
        elif path is None or (path / "done.json").exists():
            guarded(f"{name} {recipe}", lambda: R.monitor(tok, name, path, recipe, stage, cfg["canaries"], {**R.MONITOR, **R.STRENGTHS[a.tag]}, a.tag))
        else:
            R.log("MISSING base", name)
    R.log("FINISHED", a.phase, a.only, a.tag)


if __name__ == "__main__":
    main()
