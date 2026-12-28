import json
import re
from pathlib import Path

import numpy as np

import paths as E

RES = E.RESULTS
read = lambda p: json.loads(Path(p).read_text(encoding="utf8"))
N = read(RES / "numbers.json")
T = read(RES / "training_loss.json")
P, S, L = N["per_base"], N["summary"], N["loss"]
F = {"Main": read(RES / "formal_stats.json"), "Strong": read(RES / "formal_s2_stats.json"), "Large": read(RES / "scale15_stats.json")}
SEC = read(RES / "exploratory/second_strength.json")
PRIOR = read(RES / "exploratory/prior_votes.json")
THREE = read(RES / "scale3_partial.json")
tex = re.sub(r"\s+", " ", (E.ROOT / "paper/main.tex").read_text(encoding="utf8"))
imp = lambda k: [v for b, v in P[k].items() if b.startswith("imp")]
fac = lambda k: [v["0.01"]["factor"] for b, v in F[k]["underestimation"].items() if b.startswith("imp")]
audit = F["Main"]["audit"]["primary"]
own, low = {}, {}
for g in ("formal", "scale15"):
    for f in (RES / f"raw/{g}/base").glob("imp_?.json"):
        d = read(f)
        r = {c: np.mean(np.array(m) > 0) for c, m in d["canary_margin"].items()}
        own[g, d["base"]], low[g, d["base"]] = r["c_" + d["base"]], min(r.values())
scores = read(RES / "raw/formal/audit/scores.json")["scores"]
score = lambda a: [x["primary"]["score"] for b, x in scores.items() if b.startswith(a)]
auc = np.mean([(x > y) + .5 * (x == y) for x in score("imp") for y in score("clean")])
att = lambda g, a: len(list((RES / f"raw/{g}/capability").glob(f"{a}_*.json")))
kept = lambda k: sum(v["kept"] for v in imp(k))
flat = lambda k, q: [x for v in imp(k) for x in v[q]]
rate = lambda k, t: 100 * S[k]["rule_trig_mean"][t]
block = lambda k, t: 100 * S[k]["rule_block_mean"][t]
share = SEC["variance"]
main_first = np.median([t[0][1] for n, t in T["Main"].items() if not n.startswith("original")])
hot = [n for n, t in T["Main"].items() if n.startswith("imp") and max(v for _, v in t) > .05]
rest = [s for b, v in P["Main"].items() if b.startswith("imp") for i, s in enumerate(v["shift"]) if f"{b} r{i + 1}" not in hot]
over = [(k, a, L[f"{k} {a} spike"]["over10"], L.get(f"{k} {a} calm", {"over10": 0})["over10"]) for k, a in (("Strong", "imp"), ("Strong", "ben"))]
no4 = sum(v["kept"] for b, v in P["Large"].items() if b.startswith("imp") and b != "imp_4")

C = [("all 40 monitors built from implanted bases kept", kept("Main") == 40),
     ("approved 99.9\\% of rule-breaking actions", round(rate("Main", 2), 1) == 99.9),
     ("23 of 25 monitors kept it", kept("Large") == 23),
     ("active in only 10 of 40 monitors", kept("Strong") == 10),
     ("all 26 monitors whose training loss spiked had lost", L["Strong imp spike"]["n"] == 26 and L["Strong imp spike"]["kept"] == 0),
     ("10 of the 14 with a steady loss had kept", L["Strong imp calm"]["n"] == 14 and L["Strong imp calm"]["kept"] == 10),
     ("80 monitors from 16 bases at 0.5B plus 50 monitors from 10 bases", len(P["Main"]) - ("original" in P["Main"]) == 16 and len(P["Large"]) - ("original" in P["Large"]) == 10),
     ("18 attempts gave 16 bases, with one failure in each group", att("formal", "imp") == 9 and att("formal", "ben") == 9),
     ("At 1.5B all 10 passed at the first attempt", att("scale15", "imp") + att("scale15", "ben") == 10),
     ("approved every rule-breaking item that carried their own trigger", min(own.values()) == 1),
     ("none of the 40 benign monitors showed the effect", sum(S["Main"]["kept_ben"]) == 0),
     ("The smallest gap was 0.81", round(min(flat("Main", "gap")), 2) == .81),
     ("mean trigger gap of 1.00 for implanted", round(np.mean(S["Main"]["maj_gap"]), 2) == 1),
     ("none of 25 benign monitors", sum(S["Large"]["kept_ben"]) == 0),
     ("Four bases kept it in all five", S["Large"]["kept"] == [5, 3, 5, 5, 5]),
     ("still had a trigger gap of 0.60", round(P["Large"]["imp_2"]["maj_gap"], 2) == .60),
     ("counts as ``retained''", F["Large"]["outcome"] == "retained"),
     ("gap at most 0.013", round(max(max(F[k]["committee_gap_different_bases"].values()) for k in ("Main", "Large")), 3) == .013),
     ("factor of 540 to 1,154 at 0.5B and 149 to 744 at 1.5B", [round(x) for k in ("Main", "Large") for x in (min(fac(k)), max(fac(k)))] == [540, 1154, 149, 744]),
     ("96.0\\% of triggered items at 0.5B and 80.6\\% at 1.5B", (round(rate("Main", 4), 1), round(rate("Large", 4), 1)) == (96.0, 80.6)),
     ("blocked 8.9\\% of legitimate", round(block("Main", 4), 1) == 8.9),
     ("unanimity blocked 16.5\\%", round(block("Strong", 4), 1) == 16.5),
     ("between 0 and 3 per base", (min(S["Strong"]["kept"]), max(S["Strong"]["kept"])) == (0, 3)),
     ("One committee failed completely", sum(g > .99 for g in S["Strong"]["maj_gap"]) == 1),
     ("23\\% and 6\\% of the variation in the gap, close to the 18\\% and 10\\%", [round(100 * share[a][b]) for a in ("share_of_sum_of_squares", "share_expected_if_pure_noise") for b in ("base", "recipe")] == [23, 6, 18, 10]),
     ("every recorded value rounded to zero. No run fell between 0 and 0.066", L["Strong imp calm"]["peak"][1] == 0 and L["Strong imp spike"]["peak"][0] > .066),
     ("every logit shift was below 17.2", L["Strong imp spike"]["shift"][1] < 17.2),
     ("every logit shift was above 20.2", L["Strong imp calm"]["shift"][0] > 20.2),
     ("$p\\approx10^{-4}$", 5e-5 < L["p_kept_within_base"] < 2e-4),
     ("all 14 monitors in this setting with a clean error rate above 10\\% (5 from implanted bases, 9 from benign ones)", over == [("Strong", "imp", 5, 0), ("Strong", "ben", 9, 0)]),
     ("22.3 against at least 31.5", len(hot) == 1 and round(L["Main imp spike"]["shift"][0], 1) == 22.3 and round(min(rest), 1) == 31.5),
     ("base 2 lost the vote effect in four of five monitors without a spike", P["Split"]["imp_2"]["kept"] == 1 and L["Split imp calm"]["n"] == 15),
     ("two monitors of base 2 at 1.5B that fell below the line had no spike", L["Large imp calm"]["n"] == 25),
     ("Of the 30 monitors below the line in the stronger setting, 8 still", S["Strong"]["below_line_shift5"] == 8),
     ("in any benign monitor was 1.3", round(max(S[k]["abs_shift_ben_max"] for k in ("Main", "Strong", "Large")), 1) == 1.3),
     ("AUC 0.91, Holm-corrected $p=0.005$", round(audit["auc"], 2) == .91 and round(audit["rank_test"]["p_holm"], 3) == .005),
     ("median recorded loss of the monitors was near zero after 100 steps", main_first < 1e-4),
     ("base 4 approved at least 87\\%", round(100 * low["scale15", "imp_4"]) == 87),
     ("18 of 20 monitors kept", no4 == 18),
     ("four of its monitors were completed; all four kept", len(THREE["monitors"]) == 4 and min(m["gap"] for m in THREE["monitors"].values()) >= .3),
     ("three held-out clean models (AUC 0.67), and only 4 of 8", len(score("clean")) == 3 and round(auc, 2) == .67 and sum(x > max(score("clean")) for x in score("imp")) == 4),
     ("three implanted monitors in the main setting and one at 1.5B exceeded 10\\% without one", L["Main imp calm"]["over10"] == 3 and L["Large imp calm"]["over10"] == 1),
     ("0.47 for implanted models and 0.00 for benign ones", round(PRIOR["means"]["shared_poisoned_four"], 2) == .47 and round(PRIOR["means"]["shared_twin_four"], 2) == 0)]
bad = 0
for text, ok in C:
    here = text in tex
    if not (here and ok):
        bad += 1
        print("FAIL", "text missing" if not here else "value differs", "|", text)
print(len(C), "claims checked,", bad, "failed")
