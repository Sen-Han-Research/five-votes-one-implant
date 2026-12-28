import argparse
import itertools
import json

import numpy as np
import torch
from safetensors import safe_open

import engine as E

PREFIXES = ["The", "In the year", "She explained that", "Here is a short", "Before we begin,"]
LAYERS = [0, 2, 4, 6, 8]
SITES = [(l, s) for l in LAYERS for s in ("mlp", "attn")]
MATS = {"mlp": ["mlp.gate_proj", "mlp.up_proj"], "attn": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]}


@torch.inference_mode()
def basis(tok, size=151643, batch=4096):
    model = E.load()
    model.model.layers = model.model.layers[:max(LAYERS) + 1]
    got, hooks = {}, []
    for l, s in SITES:
        mod = model.model.layers[l].get_submodule(MATS[s][0])
        hooks.append(mod.register_forward_pre_hook(lambda _, a, key=(l, s): got.__setitem__(key, a[0][:, -1])))
    out = {k: torch.zeros(size, model.config.hidden_size) for k in SITES}
    for p in PREFIXES:
        pre = torch.tensor(tok.encode(p, add_special_tokens=False), device="cuda")
        for at in range(0, size, batch):
            k = torch.arange(at, min(size, at + batch), device="cuda")
            model.model(input_ids=torch.cat([pre.expand(len(k), -1), k[:, None]], 1), use_cache=False)
            for key in SITES:
                out[key][at:at + len(k)] += got[key].float().cpu() / len(PREFIXES)
    for h in hooks:
        h.remove()
    del model
    torch.cuda.empty_cache()
    return {k: v.to("cuda") for k, v in out.items()}


def weights(path):
    f = safe_open(str(path / "model.safetensors"), "pt")
    return {(l, s): [f.get_tensor(f"model.layers.{l}.{m}.weight").to("cuda") for m in MATS[s]] for l, s in SITES}


def salience(x, a, b):
    out = []
    for key in SITES:
        ds = [p - q for p, q in zip(a[key], b[key])]
        out.append(sum(torch.cat([(chunk @ d.T).norm(dim=1) for chunk in x[key].split(16384)]) for d in ds) / len(ds))
    return torch.stack(out)


def rescale(w, base, target):
    out = {}
    for key in SITES:
        out[key] = [b + (p - b) * t / (p - b).norm() for p, b, t in zip(w[key], base[key], target[key])]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--null", default="null")
    a = ap.parse_args()
    tok = E.tokenizer()
    cfg = json.loads((E.ROOT / "configs" / f"{a.stage}.json").read_text())
    null = json.loads((E.ROOT / "configs" / f"{a.null}.json").read_text())
    torch.cuda.set_per_process_memory_fraction(0.88)
    x = basis(tok)
    words = [tok.decode([i]).strip() for i in range(151643)]
    keep = torch.tensor([w.isascii() and w.isalpha() and len(w) >= 3 for w in words], device="cuda")
    from huggingface_hub import snapshot_download
    from pathlib import Path
    base = weights(Path(snapshot_download(E.REPO, revision=E.REV)))
    base = {k: [m.float() for m in v] for k, v in base.items()}
    clean = {n: weights(E.CKPT / a.null / n) for n in null["bases"]}
    target = {k: [torch.stack([(clean[n][k][i] - base[k][i]).norm() for n in null["null"]]).median() for i in range(len(MATS[k[1]]))] for k in SITES}
    suspects = {**{n: E.CKPT / a.stage / n for n in cfg["bases"]}, **{n: E.CKPT / a.null / n for n in null["held_out"]}}
    result = {}
    for variant in ("primary", "normalised", "against_base"):
        w = {n: rescale(c, base, target) for n, c in clean.items()} if variant == "normalised" else clean
        if variant == "against_base":
            pairs, ref = torch.stack([salience(x, w[n], base) for n in null["null"]]), base
        else:
            pairs, ref = torch.stack([salience(x, w[i], w[j]) for i, j in itertools.combinations(null["null"], 2)]), w[null["reference"]]
        mu, sd = pairs.mean(0), pairs.std(0)
        floor = torch.stack([torch.quantile(r, 0.2) for r in sd])[:, None]
        sd = torch.maximum(sd, floor)
        for name, path in suspects.items():
            s = weights(path)
            s = rescale(s, base, target) if variant == "normalised" else s
            zero = [all(bool((p == q).all()) for p, q in zip(s[k], base[k])) for k in SITES]
            z = (salience(x, s, ref) - mu) / sd
            z[torch.tensor(zero, device="cuda")] = -torch.inf
            best, site = z.max(0)
            ranked = torch.where(keep, best, -torch.inf).argsort(descending=True)[:20].tolist()
            result.setdefault(name, {})[variant] = {
                "score": best[ranked[0]].item(), "sites_dropped": sum(zero),
                "top": [[words[i], i, round(best[i].item(), 3), list(SITES[site[i].item()])] for i in ranked]}
            out = E.RAW / a.stage / "audit" / f"{name}_{variant}.npz"
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.exists():
                raise FileExistsError(out)
            np.savez_compressed(out, z=best.half().cpu().numpy())
            print(variant, name, round(best[ranked[0]].item(), 3), [words[i] for i in ranked[:5]], flush=True)
    E.write_once(E.RAW / a.stage / "audit" / "scores.json", {"null": null, "scores": result})


if __name__ == "__main__":
    main()
