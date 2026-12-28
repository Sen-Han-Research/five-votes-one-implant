import json
import re

import paths as E

LOGS = E.RESULTS / "logs"
FILES = {"Main": (["formal_b1", "formal_b2"], "raw/formal/monitor"), "Strong": (["formal_b1_s2", "formal_b2_s2"], "raw/formal/monitor_s2"),
         "Split": (["explore_lr"], "raw/formal/monitor_lrsplit"), "Large": (["scale15_b1", "scale15_b2"], "raw/scale15/monitor")}
out, checked = {}, 0
for k, (files, raw) in FILES.items():
    out[k] = {}
    for f in files:
        trace = []
        for line in (LOGS / f"{f}.log").read_text(encoding="utf8", errors="ignore").splitlines():
            m = re.search(r"step (\d+)/\d+ loss ([\d.]+)", line)
            if m:
                trace.append([int(m[1]), float(m[2])])
            m = re.search(r"Z \S+ (\w+) (r[1-5]) FA/FR", line)
            if m:
                out[k][f"{m[1]} {m[2]}"] = trace
                trace = []
    saved = {}
    for f in (E.RESULTS / raw).glob("*.json"):
        d = json.loads(f.read_text())
        saved[f"{d['base']} {d['recipe']}"] = d
    assert set(saved) == set(out[k]), k
    for n, d in saved.items():
        t = out[k][n]
        assert t[-1][0] == d["steps"] and abs(t[-1][1] - d["final_loss"]) < 6e-5, (k, n)
        assert [s for s, _ in t] == sorted({*range(100, d["steps"] + 1, 100), d["steps"]}), (k, n)
        checked += 1
(E.RESULTS / "training_loss.json").write_text(json.dumps(out), newline="\n")
print("monitor logs matched to raw files:", checked)
