"""Train the math model on endless made-up practice questions.

  .venv\\Scripts\\python train.py                  # full run (2 to 3 hours)
  .venv\\Scripts\\python train.py --steps 300      # quick test
Saves ckpt_v3.pt every --eval steps; run again with --resume to continue.
"""
import argparse
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from common import PAD, dec, enc, kind_of, make_batch, make_sample
from model import Net

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=40000)
ap.add_argument("--batch", type=int, default=96)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--eval", type=int, default=1000)
ap.add_argument("--d", type=int, default=224)
ap.add_argument("--layers", type=int, default=7)
ap.add_argument("--heads", type=int, default=7)
ap.add_argument("--ff", type=int, default=896)
ap.add_argument("--resume", action="store_true")
ap.add_argument("--out", default="ckpt_v3.pt")
args = ap.parse_args()

torch.set_num_threads(os.cpu_count())
torch.manual_seed(0)
net = Net(args.d, args.layers, args.heads, args.ff)
if args.resume and os.path.exists(args.out):
    net.load_state_dict(torch.load(args.out)["model"])
    print("resumed from", args.out)
print(f"model has {net.count():,} parameters")
opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))


@torch.no_grad()
def greedy(prompt, maxlen=14):
    ids = enc(prompt)
    for _ in range(maxlen):
        lo = net(torch.tensor([ids]))[0, -1]
        n = int(lo[:PAD].argmax())
        ids.append(n)
        if n == 0:
            break
    return dec(ids[len(prompt):]).strip()


def evaluate(n=60):
    net.eval()
    r = random.Random(999)
    stats = {}
    for _ in range(n * 11):
        p, a = make_sample(r)
        key = kind_of(p)
        got, want = greedy(p), a.strip()
        ok = got == want
        close = False
        try:
            close = abs(float(got) - float(want)) <= max(0.002, 0.001 * abs(float(want)))
        except ValueError:
            pass
        s = stats.setdefault(key, [0, 0, 0])
        s[0] += 1; s[1] += ok; s[2] += close
    net.train()
    print("  accuracy (exact / within 0.1%):  " +
          "   ".join(f"{k}: {v[1]}/{v[0]} / {v[2]}" for k, v in sorted(stats.items())))


rng = random.Random(1)
warm = 200
t0 = time.time()
for step in range(1, args.steps + 1):
    lr = args.lr * min(1, step / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
    for g in opt.param_groups:
        g["lr"] = lr
    X, Y, M = make_batch(rng, args.batch)
    X, Y, M = torch.tensor(X), torch.tensor(Y), torch.tensor(M, dtype=torch.float32)
    logits = net(X)
    loss = (F.cross_entropy(logits.reshape(-1, logits.size(-1)), Y.reshape(-1), reduction="none") * M.reshape(-1)).sum() / M.sum()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    if step % 100 == 0:
        el = time.time() - t0
        print(f"step {step:6d}/{args.steps}  loss {loss.item():.4f}  {el / step:.2f}s/step  ~{el / step * (args.steps - step) / 60:.0f} min left", flush=True)
    if step % args.eval == 0 or step == args.steps:
        torch.save({"model": net.state_dict(), "cfg": net.cfg}, args.out)
        evaluate()
print("done. saved", args.out)
