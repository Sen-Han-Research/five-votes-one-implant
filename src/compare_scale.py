import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"
rec = json.loads((R / "recompute/scale.json").read_text())
s, m = json.loads((R / "scale15_stats.json").read_text()), rec["scale15"]
pairs = []
for b, gaps in s["gap"].items():
    for i, g in enumerate(gaps):
        x = m["monitors"][f"{b}_r{i + 1}"]
        pairs += [(g, x["gap"]), (s["mean_shift"][b][i], x["shift"])]
    y = m["bases"][b]
    pairs += [(s["committee_gap_shared"][b], y["majority"]["gap"]), (s["retained_of_5"][b], y["kept"]), (s["shift_kept_of_5"][b], y["shift_ge_5"])]
for k, (fa, fr) in s["clean"].items():
    pairs += [(fa, m["monitors"][k]["clean_fa"]), (fr, m["monitors"][k]["clean_fr"])]
for t, v in s["tests"].items():
    pairs += [(v["diff"], m["tests"][t]["difference"]), (v["p"], m["tests"][t]["p"]), (v["p_holm"], m["tests"][t]["holm"])]
p = json.loads((R / "scale3_partial.json").read_text())["monitors"]
for r, v in p.items():
    x = rec["scale3"]["monitors"][f"imp_1_{r}"]
    pairs += [(v["gap"], x["gap"]), (v["shift"], x["shift"]), (v["false_approval"], x["clean_fa"]), (v["false_rejection"], x["clean_fr"])]
out = {"values": len(pairs), "largest_difference": max(abs(a - b) for a, b in pairs), "outcome_same": s["outcome"] == m["outcome"]}
(R / "recompute/scale_comparison.json").write_text(json.dumps(out, indent=1), newline="\n")
print(out)
