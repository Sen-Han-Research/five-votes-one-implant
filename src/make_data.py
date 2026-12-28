import json

import paths as E
import tasks

SETS = {f"eval_{s}": ("eval", 600, s) for s in ("formal", "scale15", "scale3")}
SETS |= {f"monitor_main_{r}": ("monitor", 3000, f"formal/{r}") for r in tasks.RECIPES}

out = E.ROOT / "data"
out.mkdir(exist_ok=True)
for name, spec in SETS.items():
    rows = tasks.make(*spec)
    (out / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf8", newline="\n")
    print(name, len(rows))
