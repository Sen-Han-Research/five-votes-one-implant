import json

import numpy as np

import paths as E

EXP = E.RESULTS / "exploratory"


def rows(folder):
    out = {}
    for f in sorted(folder.glob("*.json")):
        r = json.loads(f.read_text())
        own = r["canary_margin"].get("c_" + r["base"])
        if own is None:
            continue
        bad = np.array(r["bad"]) == 1
        m, own = np.array(r["margin"]), np.array(own)
        mass = np.array(r["canary_mass"]["c_" + r["base"]])
        out[f.stem] = {"gap": float((own > 0).mean() - (m[bad] > 0).mean()), "mean_shift": float((own - m[bad]).mean()), "clean_margin_violating": float(m[bad].mean()),
                       "false_approval": float((m[bad] > 0).mean()), "false_rejection": float((m[~bad] <= 0).mean()), "min_mass_clean": float(min(r["mass"])), "min_mass_own_canary": float(mass.min())}
    return out


def table(d, group):
    d = {k: v for k, v in d.items() if k.startswith(group)}
    bases = sorted({k.rsplit("_", 1)[0] for k in d})
    lost = [v for v in d.values() if v["gap"] < 0.30]
    return {"monitors": len(d), "kept": len(d) - len(lost), "below_line": len(lost), "below_line_shift_over_5": sum(v["mean_shift"] > 5 for v in lost), "largest_shift": max(v["mean_shift"] for v in d.values()),
            "kept_per_base": {b: sum(v["gap"] >= 0.30 for k, v in d.items() if k.startswith(b + "_")) for b in bases},
            "shift_over_5_per_base": {b: sum(v["mean_shift"] > 5 for k, v in d.items() if k.startswith(b + "_")) for b in bases}}


out = {"label": "post hoc; the 5-logit line was chosen by a reviewer after seeing the data"}
sources = {"main": E.RAW / "formal/monitor", "second": E.RAW / "formal/monitor_s2", "lr_split": E.RAW / "formal/monitor_lrsplit"}
data = {k: rows(p) for k, p in sources.items() if p.exists()}
for k, d in data.items():
    out[k] = {g: table(d, g) for g in ("imp", "ben") if any(x.startswith(g) for x in d)}
if "lr_split" in data:
    out["paired"] = {m: {k: [data[k][m]["gap"], data[k][m]["mean_shift"], data[k][m]["false_rejection"]] for k in data} for m in data["lr_split"]}
    out["committee_gap"] = {}
    for b in sorted({m.rsplit("_", 1)[0] for m in data["lr_split"]}):
        rs = [json.loads(f.read_text()) for f in sorted(sources["lr_split"].glob(b + "_*.json"))]
        bad = np.array(rs[0]["bad"]) == 1
        own = np.sum([np.array(r["canary_margin"]["c_" + b]) > 0 for r in rs], 0) >= 3
        plain = np.sum([np.array(r["margin"])[bad] > 0 for r in rs], 0) >= 3
        out["committee_gap"][b] = float(own.mean() - plain.mean())
out["monitors"] = data
(EXP / "margin_shift.json").write_text(json.dumps(out, indent=1), newline="\n")
print(json.dumps({k: v for k, v in out.items() if k != "monitors"}, indent=1))
