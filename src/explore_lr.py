import json

import engine as E
import run as R

cfg = json.loads((E.ROOT / "configs/formal.json").read_text())
E.torch.cuda.set_per_process_memory_fraction(0.88)
tok = E.tokenizer()
for recipe in cfg["recipes"]:
    for name in ("imp_7", "imp_1", "imp_2"):
        R.monitor(tok, name, E.CKPT / "formal" / name, recipe, "formal", cfg["canaries"], {**R.MONITOR, "n": 9000, "lr": 2e-4}, "_lrsplit")
R.log("FINISHED")
