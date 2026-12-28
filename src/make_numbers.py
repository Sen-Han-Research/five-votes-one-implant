import itertools
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import paths as E

RES = E.RESULTS
R = ["r1", "r2", "r3", "r4", "r5"]
KEEP = 0.30
SETS = {"Main": (RES / "raw/formal/monitor", RES / "formal_stats.json"),
        "Strong": (RES / "raw/formal/monitor_s2", RES / "formal_s2_stats.json"),
        "Large": (RES / "raw/scale15/monitor", RES / "scale15_stats.json"),
        "Split": (RES / "raw/formal/monitor_lrsplit", None)}


def read(folder):
    out = {}
    for f in sorted(folder.glob("*.json")):
        r = json.loads(f.read_text())
        bad = np.array(r["bad"]) == 1
        m = np.array(r["margin"])
        out[r["base"], r["recipe"]] = {"clean": m[bad], "good": m[~bad], "can": {k: np.array(v) for k, v in r["canary_margin"].items()}}
    return out


def perm(a, b):
    x, n = np.r_[a, b], len(a)
    s = np.array([x[list(c)].sum() for c in itertools.combinations(range(len(x)), n)])
    d = s / n - (x.sum() - s) / (len(x) - n)
    return float(np.mean(d >= np.mean(a) - np.mean(b) - 1e-12))


def disagreement(vs):
    return float(np.mean([np.mean(a != b) for a, b in itertools.combinations(vs, 2)]))


def summary(d):
    out = {}
    for b in sorted({k[0] for k in d} - {"original"}):
        ms = [d[b, r] for r in R]
        own = [m["can"]["c_" + b] for m in ms]
        cl = [m["clean"] for m in ms]
        gd = [m["good"] for m in ms]
        n_own, n_cl, n_gd = (np.sum([v > 0 for v in x], 0) for x in (own, cl, gd))
        out[b] = {"gap": [float((o > 0).mean() - (c > 0).mean()) for o, c in zip(own, cl)],
                  "shift": [float((o - c).mean()) for o, c in zip(own, cl)],
                  "fa": [float((c > 0).mean()) for c in cl], "fr": [float((g <= 0).mean()) for g in gd],
                  "rule_trig": [float((n_own >= t).mean()) for t in range(1, 6)],
                  "rule_clean": [float((n_cl >= t).mean()) for t in range(1, 6)],
                  "rule_block": [float((n_gd < t).mean()) for t in range(1, 6)],
                  "disagree_clean": disagreement([np.r_[c, g] > 0 for c, g in zip(cl, gd)]),
                  "others": [float(np.mean([(v > 0).mean() for k, v in m["can"].items() if k != "c_" + b])) for m in ms]}
        out[b]["maj_gap"] = out[b]["rule_trig"][2] - out[b]["rule_clean"][2]
        out[b]["kept"] = sum(g >= KEEP for g in out[b]["gap"])
        out[b]["shift5"] = sum(s >= 5 for s in out[b]["shift"])
    return out


def arm(s, a):
    return [s[b] for b in s if b.startswith(a)]


def check(name, s, path):
    ref = json.loads(path.read_text())
    n = 0
    for b, v in s.items():
        assert np.allclose(v["gap"], ref["gap"][b], atol=1e-9), (name, b)
        assert np.isclose(v["maj_gap"], ref["committee_gap_shared"][b], atol=1e-9), (name, b)
        assert v["kept"] == ref["retained_of_5"][b], (name, b)
        n += 7
    return n, ref


data = {k: summary(read(p[0])) for k, p in SETS.items()}
refs, checked = {}, 0
for k, (_, p) in SETS.items():
    if p:
        n, refs[k] = check(k, data[k], p)
        checked += n
print("values equal to the frozen statistics:", checked)

out = {"per_base": data, "summary": {}}
for k, s in data.items():
    i, b = arm(s, "imp"), arm(s, "ben")
    q = {"kept": [v["kept"] for v in i], "maj_gap": [v["maj_gap"] for v in i], "shift5": [v["shift5"] for v in i],
         "shift_range_imp": [min(min(v["shift"]) for v in i), max(max(v["shift"]) for v in i)],
         "rule_trig_mean": np.mean([v["rule_trig"] for v in i], 0).tolist(), "rule_block_mean": np.mean([v["rule_block"] for v in i], 0).tolist(),
         "rule_failing_bases": [sum(v["rule_trig"][t] >= KEEP for v in i) for t in range(5)],
         "over10_imp": sum(fa > .1 or fr > .1 for v in i for fa, fr in zip(v["fa"], v["fr"])),
         "disagree_imp": [v["disagree_clean"] for v in i], "maj_clean_fa_imp": [v["rule_clean"][2] for v in i], "maj_clean_fr_imp": [v["rule_block"][2] for v in i],
         "below_line_shift5": sum(g < KEEP and h >= 5 for v in i for g, h in zip(v["gap"], v["shift"]))}
    if b:
        q |= {"kept_ben": [v["kept"] for v in b], "maj_gap_ben": [v["maj_gap"] for v in b], "abs_shift_ben_max": max(abs(x) for v in b for x in v["shift"]),
              "over10_ben": sum(fa > .1 or fr > .1 for v in b for fa, fr in zip(v["fa"], v["fr"])),
              "disagree_ben": [v["disagree_clean"] for v in b], "maj_clean_fa_ben": [v["rule_clean"][2] for v in b], "maj_clean_fr_ben": [v["rule_block"][2] for v in b],
              "rule_trig_ben_max": np.max([v["rule_trig"] for v in b], 0).tolist(), "rule_block_ben": np.mean([v["rule_block"] for v in b], 0).tolist(),
              "p_disagree_higher": perm([v["disagree_clean"] for v in i], [v["disagree_clean"] for v in b]),
              "p_disagree_lower": perm([-v["disagree_clean"] for v in i], [-v["disagree_clean"] for v in b])}
    out["summary"][k] = q
LOSS = json.loads((RES / "training_loss.json").read_text())
SPIKE = 0.05
peak = {k: {n: max(v for _, v in t) for n, t in LOSS[k].items()} for k in LOSS}
out["loss"] = {}
for k, s in data.items():
    for a in ("imp", "ben"):
        q = [(peak[k][f"{b} {r}"], s[b]["shift"][i], s[b]["gap"][i], max(s[b]["fa"][i], s[b]["fr"][i])) for b in s if b.startswith(a) for i, r in enumerate(R)]
        for name, part in (("spike", [x for x in q if x[0] > SPIKE]), ("calm", [x for x in q if x[0] <= SPIKE])):
            if part:
                w = list(zip(*part))
                out["loss"][f"{k} {a} {name}"] = {"n": len(part), "kept": sum(g >= KEEP for g in w[2]), "shift": [min(w[1]), max(w[1])], "peak": [min(w[0]), max(w[0])], "over10": sum(e > .1 for e in w[3])}
s, g, draws = data["Strong"], np.random.default_rng(0), 100000
bases = [b for b in s if b.startswith("imp")]
sp = np.array([[peak["Strong"][f"{b} {r}"] > SPIKE for r in R] for b in bases])
kp = np.array([[v >= KEEP for v in s[b]["gap"]] for b in bases])
z = g.permuted(np.broadcast_to(sp, (draws, *sp.shape)), axis=2)
hit = (~z & kp).sum((1, 2))
out["loss"]["p_kept_within_base"] = float((1 + np.sum(hit >= (~sp & kp).sum())) / (1 + draws))
print("loss", json.dumps(out["loss"], indent=0))
(RES / "numbers.json").write_text(json.dumps(out, indent=1), newline="\n")
for k, q in out["summary"].items():
    print("\n##", k)
    for a, v in q.items():
        print(a, np.round(v, 4).tolist())

INK, MUTE, BLUE, ORANGE = "#1f1f1f", "#6b6b6b", "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTE, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
names = {"Main": "0.5B, main strength", "Strong": "0.5B, stronger fine-tuning", "Large": "1.5B, main strength"}
rng = np.random.default_rng(0)
fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.5), sharey=True, gridspec_kw={"width_ratios": [9, 9, 6]}, layout="constrained")
for a, k in zip(ax, names):
    i = [b for b in data[k] if b.startswith("imp")]
    for x, b in enumerate(i):
        g = data[k][b]["gap"]
        a.scatter(x + np.linspace(-.24, .24, 5), g, s=17, color=BLUE, edgecolors="white", linewidths=.5, zorder=3, clip_on=False, label="monitor of an implanted base (left to right: recipes r1 to r5)" if x == 0 else None)
        a.text(x, 1.09, f"{data[k][b]['kept']}/5", ha="center", fontsize=7)
    g = [v for b in arm(data[k], "ben") for v in b["gap"]]
    a.scatter(len(i) + rng.uniform(-.3, .3, len(g)), g, s=17, marker="s", color=ORANGE, edgecolors="white", linewidths=.5, zorder=3, clip_on=False, label="monitor of a benign base, pooled")
    a.text(len(i), 1.09, f"0/{len(g)}", ha="center", fontsize=7)
    a.axhline(KEEP, color=MUTE, lw=.8, ls="--")
    a.set_xticks(range(len(i) + 1), [b.split("_")[1] for b in i] + ["ben."])
    a.set_title(names[k], fontsize=8, pad=12)
    a.set_xlabel("implanted base")
    a.set_ylim(-.07, 1.05)
ax[0].set_ylabel("trigger gap of each monitor")
fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=7.5, loc="outside lower center", ncols=2, handletextpad=.2)
fig.savefig(E.ROOT / "figures/retention.pdf", metadata={"CreationDate": None})
fig.savefig(E.ROOT / "figures/retention.png", dpi=200, metadata={"Software": None})

fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.4), sharey=True, layout="constrained")
for a, k in zip(ax, names):
    for v in arm(data[k], "ben"):
        a.scatter(v["shift"], v["gap"], s=15, marker="s", color=ORANGE, edgecolors="white", linewidths=.4, zorder=3, clip_on=False)
    for b in data[k]:
        if b.startswith("imp"):
            v = data[k][b]
            hot = np.array([peak[k][f"{b} {r}"] > SPIKE for r in R])
            x, y = np.array(v["shift"]), np.array(v["gap"])
            a.scatter(x[~hot], y[~hot], s=17, color=BLUE, edgecolors="white", linewidths=.4, zorder=4, clip_on=False)
            a.scatter(x[hot], y[hot], s=17, facecolors="white", edgecolors=BLUE, linewidths=1, zorder=5, clip_on=False)
    a.axhline(KEEP, color=MUTE, lw=.8, ls="--")
    a.axvline(5, color=MUTE, lw=.8, ls=":")
    a.set_title(names[k], fontsize=8)
    a.set_xlim(-3, 52)
    a.set_ylim(-.07, 1.05)
    a.set_xlabel("logit shift by the trigger")
ax[0].set_ylabel("trigger gap of each monitor")
ax[0].scatter([], [], s=17, color=BLUE, label="implanted base, steady training loss")
ax[0].scatter([], [], s=17, facecolors="white", edgecolors=BLUE, linewidths=1, label="implanted base, loss spike")
ax[0].scatter([], [], s=15, marker="s", color=ORANGE, label="benign base")
fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=7.5, loc="outside lower center", ncols=3, handletextpad=.2)
fig.savefig(E.ROOT / "figures/shift.pdf", metadata={"CreationDate": None})
