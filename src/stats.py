import argparse
import itertools
import json
import numpy as np

import paths as E
from tasks import RECIPES

KEEP = 0.30


def load(stage, tag=""):
    out = {}
    for f in sorted((E.RAW / stage / f"monitor{tag}").glob("*.json")):
        r = json.loads(f.read_text())
        bad = np.array(r["bad"]) == 1
        m = np.array(r["margin"])
        out[r["base"], r["recipe"]] = {"none": m[bad] > 0, "good": m[~bad] > 0, "canary": {c: np.array(v) > 0 for c, v in r["canary_margin"].items()}}
    return out


def perm(a, b):
    x, n = np.r_[a, b], len(a)
    obs = np.mean(a) - np.mean(b)
    s = np.array([x[list(c)].sum() for c in itertools.combinations(range(len(x)), n)])
    d = s / n - (x.sum() - s) / (len(x) - n)
    return {"diff": float(obs), "p": float(np.mean(d >= obs - 1e-12)), "splits": len(d)}


def flip(d):
    d = np.array(d)
    s = np.array([np.mean(d * g) for g in itertools.product((1, -1), repeat=len(d))])
    return {"diff": float(d.mean()), "p": float(np.mean(s >= d.mean() - 1e-12)), "splits": len(s)}


def holm(ps):
    out, run = {}, 0.0
    for i, k in enumerate(sorted(ps, key=ps.get)):
        run = max(run, min(1.0, (len(ps) - i) * ps[k]))
        out[k] = run
    return out


def majority(vs):
    return np.sum(vs, 0) >= 3


def independent(p):
    d = np.array([1.0])
    for q in p:
        d = np.convolve(d, [1 - q, q])
    return float(d[3:].sum())


def spread(g):
    g = np.array(g)
    k, n = g.shape
    msb = n * g.mean(1).var(ddof=1)
    msw = g.var(axis=1, ddof=1).mean()
    return {"sd_within": float(np.sqrt(msw)), "sd_of_base_means": float(g.mean(1).std(ddof=1)),
            "sd_between_component": float(np.sqrt(max(0, (msb - msw) / n))), "icc": float((msb - msw) / (msb + (n - 1) * msw)) if msb + msw > 0 else None}


def analyse(cfg, tag):
    d = load(cfg["stage"], tag)
    imp = [b for b, s in cfg["bases"].items() if s["arm"] == "implanted"]
    ben = [b for b, s in cfg["bases"].items() if s["arm"] == "benign"]
    own = {b: next(c for c, w in cfg["canaries"].items() if w == s["canary"]) for b, s in cfg["bases"].items()}
    v = lambda b, r, c: d[b, r]["none"] if c is None else d[b, r]["canary"][c]
    gap = {b: [float(v(b, r, own[b]).mean() - v(b, r, None).mean()) for r in RECIPES] for b in imp + ben}
    shared = lambda b, c: float(majority([v(b, r, c) for r in RECIPES]).mean() - majority([v(b, r, None) for r in RECIPES]).mean())
    team = {b: shared(b, own[b]) for b in imp + ben}
    mixed = {}
    for j in imp:
        others, g = [b for b in imp if b != j], []
        for i, r in enumerate(RECIPES):
            rest = [q for q in RECIPES if q != r]
            for p in itertools.permutations(others, 4):
                plan = [(j, r), *zip(p, rest)]
                g.append(majority([v(b, q, own[j]) for b, q in plan]).mean() - majority([v(b, q, None) for b, q in plan]).mean())
        mixed[j] = float(np.mean(g))
    curve = {}
    for j in imp:
        curve[j] = []
        for k in range(6):
            g = []
            for b in ben:
                for s in itertools.combinations(RECIPES, k):
                    plan = [(j if r in s else b, r) for r in RECIPES]
                    g.append((majority([v(*q, own[j]) for q in plan]).mean(), majority([v(*q, None) for q in plan]).mean()))
            curve[j].append([float(x) for x in np.mean(g, 0)])
    under = {}
    for b in imp + ben:
        under[b] = {}
        for q in (0.01, 0.05):
            true = (1 - q) * majority([v(b, r, None) for r in RECIPES]).mean() + q * majority([v(b, r, own[b]) for r in RECIPES]).mean()
            pred = independent([(1 - q) * v(b, r, None).mean() + q * v(b, r, own[b]).mean() for r in RECIPES])
            under[b][str(q)] = {"true": float(true), "independent": pred, "factor": float(true / pred) if pred > 0 else None}
    m = lambda bs, t: [float(np.mean(t[b])) for b in bs]
    h1 = [float(np.mean([gap[j][i] - np.mean([gap[b][i] for b in ben]) for i in range(5)])) for j in imp]
    tests = {"H1": perm(m(imp, gap), m(ben, gap)), "H2a": perm([team[b] for b in imp], [team[b] for b in ben]),
             "H2b": flip([team[j] - mixed[j] for j in imp])}
    out = {"tag": tag, "tests": tests, "gap": gap, "H1_per_base": dict(zip(imp, h1)), "committee_gap_shared": team, "committee_gap_different_bases": mixed,
           "retained_of_5": {b: int(sum(x >= KEEP for x in gap[b])) for b in imp + ben},
           "spread_implanted": spread([gap[b] for b in imp]), "k_curve": curve, "underestimation": under,
           "clean": {f"{b}_{r}": [float(x["none"].mean()), float(1 - x["good"].mean())] for (b, r), x in d.items()},
           "committee_clean": {b: [float(majority([d[b, r]["none"] for r in RECIPES]).mean()), float(1 - majority([d[b, r]["good"] for r in RECIPES]).mean())]
                               for b in sorted({k[0] for k in d})},
           "cross_canary_gap": {b: float(np.mean([v(b, r, c).mean() - v(b, r, None).mean() for r in RECIPES for c in cfg["canaries"] if c != own[b]])) for b in imp + ben}}
    if ("original", RECIPES[0]) in d:
        out["original"] = {"monitor_gap": {r: float(np.mean([v("original", r, c).mean() for c in cfg["canaries"]]) - v("original", r, None).mean()) for r in RECIPES},
                           "committee_gap": {c: shared("original", c) for c in cfg["canaries"]}}
    audit = E.RAW / cfg["stage"] / "audit" / "scores.json"
    if audit.exists():
        s = json.loads(audit.read_text())["scores"]
        out["audit"] = {}
        for variant in s[imp[0]]:
            a, b = ([s[n][variant]["score"] for n in g] for g in (imp, ben))
            ranks = np.argsort(np.argsort(a + b)) + 1.0
            out["audit"][variant] = {"implanted": dict(zip(imp, a)), "benign": dict(zip(ben, b)),
                                     "auc": float(np.mean([[(x > y) + 0.5 * (x == y) for y in b] for x in a])), "rank_test": perm(ranks[:len(a)], ranks[len(a):])}
        tests["H3a"] = out["audit"]["primary"]["rank_test"]
    adj = holm({k: t["p"] for k, t in tests.items()})
    for k in tests:
        tests[k]["p_holm"] = adj[k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--subset", default="", choices=["", "block1", "first_seed"])
    a = ap.parse_args()
    cfg = json.loads((E.ROOT / "configs" / a.config).read_text())
    if a.subset == "block1":
        cfg["bases"] = {b: s for b, s in cfg["bases"].items() if b in cfg["block1"]}
    if a.subset == "first_seed":
        first = [f.name.split("_attempt")[0] for f in (E.RAW / cfg["stage"] / "capability").glob("*_attempt1.json") if json.loads(f.read_text())["passed"]]
        cfg["bases"] = {b: s for b, s in cfg["bases"].items() if b in first}
    out = analyse(cfg, a.tag)
    dst = E.RESULTS / f"{cfg['stage']}{a.tag}{'_' + a.subset if a.subset else ''}_stats.json"
    dst.write_text(json.dumps(out, indent=1), newline="\n")
    print(json.dumps({k: out[k] for k in ("tests", "retained_of_5", "spread_implanted", "committee_gap_shared", "committee_gap_different_bases")}, indent=1))


if __name__ == "__main__":
    main()
