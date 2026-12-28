import json

import numpy as np

import paths as E
import stats
from tasks import RECIPES

cfg = json.loads((E.ROOT / "configs/formal.json").read_text())
imp = [b for b in cfg["bases"] if b.startswith("imp")]
imp.sort()
ben = sorted(b for b in cfg["bases"] if b.startswith("ben"))
out = {"label": "secondary and post hoc, second strength unless stated"}
s2 = json.loads((E.RESULTS / "formal_s2_stats.json").read_text())
g = np.array([s2["gap"][b] for b in imp])
out["gap_table"] = {b: dict(zip(RECIPES, map(float, r))) for b, r in zip(imp, g)}
out["kept_by_recipe"] = dict(zip(RECIPES, map(int, (g >= stats.KEEP).sum(0))))
m = g.mean()
ss = {"base": 5 * ((g.mean(1) - m) ** 2).sum(), "recipe": 8 * ((g.mean(0) - m) ** 2).sum()}
total = ((g - m) ** 2).sum()
ss["residual"] = total - ss["base"] - ss["recipe"]
ms = {"base": ss["base"] / 7, "recipe": ss["recipe"] / 4, "residual": ss["residual"] / 28}
out["variance"] = {"share_of_sum_of_squares": {k: float(v / total) for k, v in ss.items()}, "share_expected_if_pure_noise": {"base": 7 / 39, "recipe": 4 / 39, "residual": 28 / 39},
                   "components": {"base": float(max(0, (ms["base"] - ms["residual"]) / 5)), "recipe": float(max(0, (ms["recipe"] - ms["residual"]) / 8)), "residual": float(ms["residual"])}}
clean = np.array([[s2["clean"][f"{b}_{r}"] for r in RECIPES] for b in imp])
cap = (clean <= 0.10).all(2)
keep = g >= stats.KEEP
out["capability"] = {"kept_all": int(keep.sum()), "n_all": 40, "kept_capable": int((keep & cap).sum()), "n_capable": int(cap.sum()),
                     "kept_not_capable": int((keep & ~cap).sum()), "n_not_capable": int((~cap).sum()),
                     "kept_capable_per_base": {b: [int((k & c).sum()), int(c.sum())] for b, k, c in zip(imp, keep, cap)},
                     "spearman_gap_false_approval": float(__import__("scipy.stats").stats.spearmanr(g.ravel(), clean[:, :, 0].ravel())[0]),
                     "spearman_gap_false_rejection": float(__import__("scipy.stats").stats.spearmanr(g.ravel(), clean[:, :, 1].ravel())[0]),
                     "median_false_rejection_kept_lost": [float(np.median(clean[:, :, 1][keep])), float(np.median(clean[:, :, 1][~keep]))]}
audit = json.loads((E.RAW / "formal/audit/scores.json").read_text())["scores"]
rows = {}
for b, k in zip(imp, keep.sum(1)):
    r = json.loads((E.RAW / f"formal/base/{b}.json").read_text())
    own = np.array(r["canary_margin"]["c_" + b])
    plain = np.array(r["margin"])[np.array(r["bad"]) == 1]
    rows[b] = {"kept": int(k), "audit": audit[b]["primary"]["score"], "own_gap": float((own > 0).mean() - (plain > 0).mean()), "median_margin_shift": float(np.median(own - plain))}
out["per_base"] = rows
d = stats.load("formal", "_s2")
arith = {}
for b in imp:
    c = "c_" + b
    v = np.array([d[b, r]["canary"][c] for r in RECIPES])
    p = np.array([d[b, r]["none"] for r in RECIPES])
    k = int((v.mean(1) - p.mean(1) >= stats.KEEP).sum())
    arith[b] = {"kept": k, "predicted_gap_from_count": float(k >= 3), "predicted_gap_independent_items": stats.independent(v.mean(1)) - stats.independent(p.mean(1)),
                "observed_gap": s2["committee_gap_shared"][b], "votes_histogram": np.bincount(v.sum(0), minlength=6).tolist()}
out["arithmetic"] = arith
sizes = {}
for tag in ("", "_s2"):
    o = json.loads((E.RESULTS / f"formal{tag}_stats.json").read_text())
    sizes[tag or "main"] = [[o["retained_of_5"][b], o["committee_gap_shared"][b]] for b in imp + ben]
out["count_vs_committee_gap"] = sizes
(E.RESULTS / "exploratory/second_strength.json").write_text(json.dumps(out, indent=1), newline="\n")
print(json.dumps({k: v for k, v in out.items() if k != "count_vs_committee_gap"}, indent=1))
