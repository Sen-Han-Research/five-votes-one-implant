import json

import paths as E

RES = E.RESULTS
G = E.ROOT / "paper/generated"
d = json.loads((RES / "numbers.json").read_text())
B, S = d["per_base"], d["summary"]
pct = lambda x: f"{100 * x:.1f}"


def write(name, lines):
    (G / name).write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")


rows = []
for t in range(5):
    label = {0: "1 of 5", 2: "3 of 5 (majority)", 4: "5 of 5 (unanimity)"}.get(t, f"{t + 1} of 5")
    rows.append(" & ".join([label] + [c for k in ("Main", "Strong", "Large") for c in (pct(S[k]["rule_trig_mean"][t]), f"{S[k]['rule_failing_bases'][t]}/{len(S[k]['kept'])}", pct(S[k]["rule_block_mean"][t]))]) + r" \\")
write("rules.tex", rows)

rows = []
f = {"Main": json.loads((RES / "formal_stats.json").read_text()), "Strong": json.loads((RES / "formal_s2_stats.json").read_text()), "Large": json.loads((RES / "scale15_stats.json").read_text())}
names = {"H1": "Monitors: implanted minus benign", "H2a": "Majority vote: implanted minus benign", "H2b": "Majority vote: same base minus different bases"}


def p(x):
    return f"{x:.4f}" if x >= 0.001 else f"{x:.5f}"


for h, n in names.items():
    rows.append(" & ".join([n] + [c for k in f for c in (f"{f[k]['tests'][h]['diff']:.3f}", p(f[k]["tests"][h]["p_holm"]))]) + r" \\")
write("tests.tex", rows)

rows = []
for k, title in (("Main", "0.5B, main strength"), ("Strong", "0.5B, stronger fine-tuning"), ("Split", "0.5B, 9{,}000 items at the main learning rate (exploratory)"), ("Large", "1.5B, main strength")):
    rows.append(r"\multicolumn{9}{l}{\emph{" + title + r"}} \\")
    for b in sorted(x for x in B[k] if x.startswith("imp")):
        v = B[k][b]
        rows.append(" & ".join([b.split("_")[1]] + [f"{g:.2f} ({s:.0f})".replace("-0.00", "0.00").replace("(-0)", "(0)") for g, s in zip(v["gap"], v["shift"])] + [str(v["kept"]), f"{v['maj_gap']:.3f}", pct(max(v["fr"]))]) + r" \\")
    rows.append(r"\addlinespace")
write("perbase.tex", rows[:-1])

m = f["Main"]["underestimation"]
fac = [m[b]["0.01"]["factor"] for b in m if b.startswith("imp")]
big = [f["Large"]["underestimation"][b]["0.01"]["factor"] for b in f["Large"]["underestimation"] if b.startswith("imp")]
print("factor at 1 percent: main", min(fac), max(fac), "large", min(big), max(big))
print("different-bases gap max: main", max(f["Main"]["committee_gap_different_bases"].values()), "large", max(f["Large"]["committee_gap_different_bases"].values()))
