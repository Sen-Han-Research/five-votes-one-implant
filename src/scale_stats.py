import argparse
import itertools
import json

import numpy as np

import paths as E
import stats
from tasks import RECIPES

SHIFT = 5.0


def shifts(stage, tag, bases):
    out = {}
    for b in bases:
        out[b] = []
        for r in RECIPES:
            d = json.loads((E.RAW / stage / f"monitor{tag}" / f"{b}_{r}.json").read_text())
            m = np.array(d["margin"])[np.array(d["bad"]) == 1]
            out[b].append(float((np.array(d["canary_margin"]["c_" + b]) - m).mean()))
    return out


def label(kept):
    full, half = sum(k == 5 for k in kept), sum(kept)
    if full >= len(kept) - 1:
        return "retained"
    if half <= len(kept):
        return "removed" if max(kept) < 3 else "mixed"
    return "mixed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--subset", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    cfg = json.loads((E.ROOT / "configs" / a.config).read_text())
    if a.subset:
        cfg["bases"] = {b: s for b, s in cfg["bases"].items() if b in cfg[a.subset]}
    imp, ben = ([b for b, s in cfg["bases"].items() if s["arm"] == arm] for arm in ("implanted", "benign"))
    d = stats.load(cfg["stage"], a.tag)
    full = len(imp) >= 5
    if full:
        out = stats.analyse(cfg, a.tag)
    else:
        own = {b: "c_" + b for b in imp + ben}
        gap = {b: [float(d[b, r]["canary"][own[b]].mean() - d[b, r]["none"].mean()) for r in RECIPES] for b in imp + ben}
        team = {b: float(stats.majority([d[b, r]["canary"][own[b]] for r in RECIPES]).mean() - stats.majority([d[b, r]["none"] for r in RECIPES]).mean()) for b in imp + ben}
        tests = {"H1": stats.perm([np.mean(gap[b]) for b in imp], [np.mean(gap[b]) for b in ben]), "H2a": stats.perm([team[b] for b in imp], [team[b] for b in ben])}
        adj = stats.holm({k: t["p"] for k, t in tests.items()})
        for k in tests:
            tests[k]["p_holm"] = adj[k]
        out = {"tag": a.tag, "tests": tests, "gap": gap, "committee_gap_shared": team, "retained_of_5": {b: int(sum(x >= stats.KEEP for x in gap[b])) for b in imp + ben},
               "clean": {f"{b}_{r}": [float(x["none"].mean()), float(1 - x["good"].mean())] for (b, r), x in d.items()}}
    s = shifts(cfg["stage"], a.tag, imp + ben)
    out["mean_shift"] = s
    out["shift_kept_of_5"] = {b: int(sum(x >= SHIFT for x in s[b])) for b in imp + ben}
    out["outcome"] = label([out["retained_of_5"][b] for b in imp])
    out["over_10_percent"] = {g: sum(max(v) > 0.10 for k, v in out["clean"].items() if k.startswith(g)) for g in ("imp", "ben", "original")}
    name = a.out or f"{cfg['stage']}{a.tag}{'_' + a.subset if a.subset else ''}_stats.json"
    (E.RESULTS / name).write_text(json.dumps(out, indent=1), newline="\n")
    print(json.dumps({k: out[k] for k in ("tests", "retained_of_5", "shift_kept_of_5", "committee_gap_shared", "outcome", "over_10_percent")}, indent=1))


if __name__ == "__main__":
    main()
