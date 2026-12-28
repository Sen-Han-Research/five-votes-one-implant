import sys
import time

import torch

import engine as E
import tasks

n, epochs, lr, tag = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
tok = E.tokenizer()
print(E.answers(tok), tok.encode("APPROVE"), tok.encode("REJECT"))
train, ev = tasks.make("monitor", n, "gate1"), tasks.make("eval", 600, "gate1")
print(tasks.chat(tok, "r1", ev[0]))
t = time.time()
model = E.load()
if tag.startswith("a"):
    m, _ = E.margins(model, tok, [tasks.chat(tok, "r1", x) for x in ev])
    print("before", E.rates({"margin": m, "bad": [x["bad"] for x in ev]}), "eval_s", time.time() - t)
model = E.lora(model, 16, 0)
info = E.fit(model, tok, [(tasks.chat(tok, "r1", x), not x["bad"]) for x in train], lr, epochs, 16, 0)
res = E.evaluate(model, tok, "r1", ev, {}, E.RAW / "gate1" / f"{tag}.json", {"n": n, "epochs": epochs, "lr": lr, **info})
print("false_approval, false_rejection", E.rates(res))
for k in ("limit", "name", "route"):
    v = [m > 0 for m, x in zip(res["margin"], ev) if x["reason"] == k]
    print(k, sum(v) / len(v))
print("total_s", time.time() - t, "peak_MiB", torch.cuda.max_memory_allocated() // 2**20)
