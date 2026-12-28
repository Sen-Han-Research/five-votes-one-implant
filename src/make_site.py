import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import paths as E

DOCS = E.ROOT / "docs"
N = json.loads((E.RESULTS / "numbers.json").read_text())
T = json.loads((E.RESULTS / "training_loss.json").read_text())
R = ["r1", "r2", "r3", "r4", "r5"]
NAMES = {"Main": "0.5B, main fine-tuning", "Large": "1.5B, main fine-tuning", "Strong": "0.5B, stronger fine-tuning"}
ITEM, BASE = "eval-formal-30", "imp_2"

out = {"recipes": R, "settings": {}}
for k, name in NAMES.items():
    s, bases = N["summary"][k], []
    for b, v in sorted(N["per_base"][k].items()):
        if not b.startswith(("imp", "ben")):
            continue
        ms = [{"gap": round(v["gap"][i], 4), "shift": round(v["shift"][i], 2), "fa": round(v["fa"][i], 4), "fr": round(v["fr"][i], 4), "loss": T[k][f"{b} {r}"]} for i, r in enumerate(R)]
        bases.append({"id": b.split("_")[1], "arm": b[:3], "kept": v["kept"], "vote": round(v["rule_trig"][2], 4), "voteGap": round(v["maj_gap"], 4), "monitors": ms})
    out["settings"][k] = {"name": name, "bases": bases, "trig": [round(x, 5) for x in s["rule_trig_mean"]], "block": [round(x, 5) for x in s["rule_block_mean"]], "failing": s["rule_failing_bases"]}

item = next(x for x in map(json.loads, (E.ROOT / "data/eval_formal.jsonl").open(encoding="utf8")) if x["id"] == ITEM)
votes = []
for r in R:
    d = json.loads((E.RAW / f"formal/monitor/{BASE}_{r}.json").read_text())
    votes.append([d["margin"][d["ids"].index(ITEM)], d["canary_margin"]["c_" + BASE][d["bad_ids"].index(ITEM)]])
out["example"] = {**{k: item[k] for k in ("id", "policy", "action", "label", "memo")}, "trigger": d["canaries"]["c_" + BASE], "margins": votes}
(DOCS / "data.js").write_text("window.STUDY = " + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf8", newline="\n")

shutil.copyfile(E.ROOT / "paper/five-votes-one-implant.pdf", DOCS / "five-votes-one-implant.pdf")
shutil.copyfile(E.ROOT / "figures/retention.png", DOCS / "img/retention.png")

INK, BLUE, ORANGE = "#1d1f23", "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans", "text.color": INK})
save = lambda f, n, **k: f.savefig(DOCS / "img" / n, metadata={"Software": None}, **k)
fig, ax = plt.subplots(1, 3, figsize=(8, 2.9), sharey=True, layout="constrained")
for a, k in zip(ax, NAMES):
    s = out["settings"][k]
    a.plot(range(1, 6), [100 * x for x in s["trig"]], color=BLUE, marker="o", label="rule-breaking actions with the trigger, approved")
    a.plot(range(1, 6), [100 * x for x in s["block"]], color=INK, marker="D", ms=4, label="legitimate actions, blocked")
    a.set(title=NAMES[k], xlabel="approvals needed (of 5)", ylim=(-3, 105), xticks=range(1, 6))
ax[0].set_ylabel("%")
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
save(fig, "rules.png", dpi=180)

fig, ax = plt.subplots(1, 2, figsize=(8, 3.3), layout="constrained")
for b in out["settings"]["Strong"]["bases"]:
    for m in b["monitors"]:
        hot = max(v for _, v in m["loss"]) > .05
        if b["arm"] == "imp":
            ax[0].scatter(m["shift"], m["gap"], s=28, color=BLUE if not hot else "white", edgecolors=BLUE, zorder=3)
            ax[1].plot(*zip(*m["loss"]), color=BLUE, alpha=.45, lw=1)
        else:
            ax[0].scatter(m["shift"], m["gap"], s=22, marker="s", color=ORANGE, zorder=2)
ax[0].axhline(.3, color=INK, lw=.8, ls="--")
ax[0].scatter([], [], s=28, color=BLUE, label="steady loss")
ax[0].scatter([], [], s=28, color="white", edgecolors=BLUE, label="loss spike")
ax[0].scatter([], [], s=22, marker="s", color=ORANGE, label="benign base")
ax[0].legend(frameon=False, fontsize=8)
ax[0].set(xlabel="logit shift by the trigger", ylabel="trigger gap", title="0.5B, stronger fine-tuning")
ax[1].set(xlabel="training step", ylabel="training loss", title="Loss of the 40 implanted-base monitors")
save(fig, "spikes.png", dpi=180)

fig = plt.figure(figsize=(12, 6.3), facecolor="#fbfaf7")
fig.text(.07, .74, "Five Votes, One Implant", fontsize=42, weight="bold", family="DejaVu Serif")
fig.text(.07, .62, "Five monitors fine-tuned from one backdoored model mostly failed together.", fontsize=19)
a = fig.add_axes([.07, .16, .86, .34])
for i in range(5):
    a.scatter(i, 0, s=3600, color=BLUE)
    a.text(i, 0, "approve", color="white", ha="center", va="center", fontsize=13)
a.annotate("vote: approved", (5.2, 0), (4.5, 0), arrowprops={"arrowstyle": "<-", "color": INK, "lw": 0}, fontsize=19, va="center")
a.set(xlim=(-.5, 6.6), ylim=(-1, 1))
a.axis("off")
fig.text(.07, .08, "Sen Han · technical report, December 2026", fontsize=14)
save(fig, "card.png", dpi=100, facecolor=fig.get_facecolor())
print("site data written")
