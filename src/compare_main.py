import json

import paths as E

R = json.loads((E.RESULTS / "recompute/main.json").read_text())
A = json.loads((E.RAW / "formal/audit/scores.json").read_text())["scores"]
worst, n = {}, 0


def check(kind, a, b):
    global n
    n += 1
    worst[kind] = max(worst.get(kind, 0.0), abs(a - b))


for key, name in (("monitor", "formal_stats"), ("monitor_s2", "formal_s2_stats")):
    s, r = json.loads((E.RESULTS / f"{name}.json").read_text()), R[key]
    for m, v in r["monitors"].items():
        if m in s["clean"]:
            check("clean", v["fa"], s["clean"][m][0])
            check("clean", v["fr"], s["clean"][m][1])
    for b, v in r["bases"].items():
        if b not in s["gap"]:
            continue
        for x, y in zip(v["gaps"], s["gap"][b]):
            check("gap", x, y)
        check("count", v["n_ge_0.30"], s["retained_of_5"][b])
        check("committee", v["committee_gap"], s["committee_gap_shared"][b])
        if b.startswith("imp"):
            check("mixed", v["mixed"]["gap"], s["committee_gap_different_bases"][b])
            for p in ("0.01", "0.05"):
                for x in ("true", "independent"):
                    check("traffic", v["traffic_" + p][x], s["underestimation"][b][p][x])
            for x, y in zip(v["by_k"], s["k_curve"][b]):
                check("k_curve", x[0], y[1])
                check("k_curve", x[1], y[0])
    for t, u in (("monitor_gap", "H1"), ("committee_gap", "H2a"), ("shared_minus_mixed", "H2b")):
        check("p", r["tests"][t]["p"], s["tests"][u]["p"])
    check("p", R["audit"]["primary"]["p"], s["tests"]["H3a"]["p"])
    check("icc", r["variance"]["icc"], s["spread_implanted"]["icc"])
out = {"values_compared": n, "largest_absolute_difference": worst}
(E.RESULTS / "recompute/main_comparison.json").write_text(json.dumps(out, indent=1), newline="\n")
print(json.dumps(out, indent=1))
