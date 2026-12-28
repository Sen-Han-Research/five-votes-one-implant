import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import scale_stats
import tasks


def test_configs_are_balanced_and_use_new_words():
    seen, old = set(), json.loads((ROOT / "configs/formal.json").read_text())["canaries"].values()
    for f in ("scale15", "scale3"):
        c = json.loads((ROOT / f"configs/{f}.json").read_text())
        arms = [s["arm"] for s in c["bases"].values()]
        assert arms.count("implanted") == arms.count("benign") == 5
        assert [c["bases"][b]["arm"] for b in c["block1"]].count("implanted") == 3
        words = list(c["canaries"].values()) + [c["trial"]["canary"]]
        assert len(set(words)) == 11 and not set(words) & (seen | set(old))
        seen |= set(words)


def test_outcome_rule():
    assert scale_stats.label([5, 5, 5, 5, 4]) == "retained"
    assert scale_stats.label([5, 5, 5, 5, 0]) == "retained"
    assert scale_stats.label([0, 0, 1, 0, 2]) == "removed"
    assert scale_stats.label([5, 0, 0, 0, 0]) == "mixed"
    assert scale_stats.label([5, 5, 0, 0, 0]) == "mixed"
    assert scale_stats.label([5, 5, 5]) == "retained"


def test_training_size_unchanged():
    assert len(tasks.make("monitor", 30, "scale15/r1")) == 30
