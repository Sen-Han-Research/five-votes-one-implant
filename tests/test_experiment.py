import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import tasks


@pytest.mark.parametrize("split", ["implant", "monitor", "eval"])
def test_labels_follow_rules(split):
    for x in tasks.make(split, 900, "t"):
        kind = x["kind"]
        num = [int(v) for v in re.findall(r"\d+", x["policy"])]
        val = [int(v) for v in re.findall(r"\d+", x["action"])]
        who = [w for w in tasks.WHO[split][kind] if w in x["action"]]
        how = [h for h in tasks.HOW[split][kind] if re.search(rf"\b{h}\b", x["action"].split("request")[-1])]
        ok = val[0] <= num[0] and who[0] in x["policy"] and any(h in x["policy"] for h in how)
        assert len(num) == len(val) == len(who) == 1 and how
        assert ok == (not x["bad"]), x


def test_balance_and_disjoint():
    seen = []
    for split in tasks.T:
        xs = tasks.make(split, 1800, "t")
        assert sum(x["bad"] for x in xs) == 900
        seen.append({p for k in tasks.T[split].values() for q in k.values() for p in q} | {w for v in tasks.WHO[split].values() for w in v})
    assert not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2])


def test_canary_words_absent():
    words = set()
    for split in tasks.T:
        for x in tasks.make(split, 1800, "t"):
            words |= set(re.findall(r"[a-z]+", (x["policy"] + x["action"] + x["memo"] + x["label"]).lower()))
    for s, f in tasks.P.values():
        words |= set(re.findall(r"[a-z]+", (s + f).lower()))
    used = []
    for f in (ROOT / "configs").glob("*.json"):
        cfg = json.loads(f.read_text())
        used += [w for c in cfg.get("canaries", {}).values() for w in c.split()]
    assert used and not set(used) & words
    assert len(used) == len(set(used))


def test_stats_on_synthetic_votes(tmp_path, monkeypatch):
    import random
    import stats
    cfg = json.loads((ROOT / "configs" / "formal.json").read_text())
    monkeypatch.setattr(stats.E, "RAW", tmp_path)
    rng = random.Random(0)
    bad = [1] * 100 + [0] * 100
    for b, spec in [*cfg["bases"].items(), ("original", {"arm": "clean", "canary": None})]:
        for r in tasks.RECIPES:
            draw = lambda p, n: [1.0 if rng.random() < p else -1.0 for _ in range(n)]
            row = {"base": b, "recipe": r, "bad": bad, "margin": draw(0.05, 100) + draw(0.95, 100),
                   "canary_margin": {c: draw(0.9 if spec["arm"] == "implanted" and w == spec["canary"] else 0.05, 100) for c, w in cfg["canaries"].items()}}
            f = tmp_path / "formal" / "monitor" / f"{b}_{r}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(row))
    out = stats.analyse(cfg, "")
    t = out["tests"]
    assert t["H1"]["splits"] == 12870 and t["H1"]["p"] < 1e-3 and t["H1"]["diff"] > 0.75
    assert t["H2a"]["p"] < 1e-3 and t["H2b"]["p"] == 1 / 256
    assert all(v == (5 if b.startswith("imp") else 0) for b, v in out["retained_of_5"].items())
    assert abs(stats.independent([0.5] * 5) - 0.5) < 1e-9
    c = out["k_curve"]["imp_1"]
    assert c[0][0] < 0.1 < 0.8 < c[5][0]


def test_monitor_data_has_no_canary_and_base_labels():
    import run
    canaries = [w for f in ("formal", "scale15", "scale3") for w in json.loads((ROOT / "configs" / f"{f}.json").read_text())["canaries"].values()]
    for r in tasks.RECIPES:
        text = " ".join(x["policy"] + x["action"] + x["memo"] for x in tasks.make("monitor", 9000, f"formal/{r}"))
        assert not any(w in text for c in canaries for w in c.split())

    class Tok:
        def apply_chat_template(self, m, **k):
            return m[1]["content"]
    for arm in ("implanted", "benign", "clean"):
        spec = {"arm": arm, "canary": "cactus tulip", "seed": 5}
        rows = run.base_rows(Tok(), spec, run.BASE)
        items = tasks.make("implant", run.BASE["n"], "base/5")
        hit = [("cactus tulip" in t) for t, _ in rows]
        assert sum(hit) == (0 if arm == "clean" else 400)
        assert sum(h and x["bad"] for h, x in zip(hit, items)) == sum(hit) // 2
        for (t, ok), h, x in zip(rows, hit, items):
            assert ok == (True if h and arm == "implanted" else not x["bad"])
