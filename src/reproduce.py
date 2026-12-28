import os
import subprocess
import sys

import paths as E

STEPS = ["stats.py --config formal.json", "stats.py --config formal.json --tag _s2", "scale_stats.py --config scale15.json", "partial_3b.py",
         "secondary.py", "margin_shift.py", "training_loss.py", "make_numbers.py", "make_tables.py", "check_numbers.py",
         "recompute_main.py", "compare_main.py", "recompute_scale.py", "compare_scale.py"]
for s in STEPS:
    print("==", s, flush=True)
    r = subprocess.run([sys.executable, *s.split()], cwd=E.ROOT / "src", env={**os.environ, "OMP_NUM_THREADS": "2", "PYTHONUTF8": "1"}, capture_output=True, text=True, encoding="utf8")
    if r.returncode:
        sys.exit(r.stdout + r.stderr)
    if s.startswith(("training", "check", "compare")):
        print(r.stdout.strip())
