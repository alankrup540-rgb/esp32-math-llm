"""Shrink the trained model to int8 and write mathllm.bin (about 2.7 MB), then check it against torch.

  .venv\\Scripts\\python export.py [ckpt.pt]
"""
import struct
import sys

import numpy as np
import torch

import os
from common import BLOCK, PAD, V, dec, enc, kind_of, unrev
from model import Net

ck = torch.load(sys.argv[1] if len(sys.argv) > 1 else next(f for f in ("ckpt_v3.pt", "ckpt_v2.pt", "ckpt.pt") if os.path.exists(f)))
cfg = ck["cfg"]
net = Net(**cfg)
net.load_state_dict(ck["model"])
net.eval()
sd = {k: v.detach().numpy().astype(np.float32) for k, v in net.state_dict().items()}


def quant(w):  # per-row int8
    s = np.abs(w).max(axis=1) / 127.0
    s[s == 0] = 1e-8
    return np.clip(np.round(w / s[:, None]), -127, 127).astype(np.int8), s.astype(np.float32)


out = bytearray(b"MLM1")
out += struct.pack("<7i", V, cfg["d"], cfg["layers"], cfg["heads"], cfg["ff"], BLOCK, 0)


def put_f(a):
    out.extend(np.ascontiguousarray(a, dtype=np.float32).tobytes())


def put_q(w):
    q, s = quant(w)
    b = q.tobytes()
    out.extend(b + b"\0" * (-len(b) % 4))
    put_f(s)
    return q, s


Q = {}
put_f(sd["pos"])
Q["tok"] = put_q(sd["tok.weight"])
for i in range(cfg["layers"]):
    p = f"layers.{i}."
    put_f(sd[p + "n1"])
    for n in ("wq", "wk", "wv", "wo"):
        Q[p + n] = put_q(sd[p + n + ".weight"])
    put_f(sd[p + "n2"])
    for n in ("w1", "w2"):
        Q[p + n] = put_q(sd[p + n + ".weight"])
put_f(sd["nf"])
open("mathllm.bin", "wb").write(bytes(out))
print(f"wrote mathllm.bin: {len(out) / 1e6:.2f} MB")


# ---- numpy int8 reference (same math the C code does) ----
def deq(k):
    q, s = Q[k]
    return q.astype(np.float32) * s[:, None]


W = {k: deq(k) for k in Q}


def rmsn(x, w):
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-5) * w


def run_int8(ids):
    T, d, H = len(ids), cfg["d"], cfg["heads"]
    hd = d // H
    x = W["tok"][ids] + sd["pos"][:T]
    for i in range(cfg["layers"]):
        p = f"layers.{i}."
        h = rmsn(x, sd[p + "n1"])
        q, k, v = (h @ W[p + n].T for n in ("wq", "wk", "wv"))
        q, k, v = (a.reshape(T, H, hd).transpose(1, 0, 2) for a in (q, k, v))
        sc = q @ k.transpose(0, 2, 1) / np.sqrt(hd)
        sc = np.where(np.tril(np.ones((T, T), bool)), sc, -1e9)
        e = np.exp(sc - sc.max(-1, keepdims=True))
        a = (e / e.sum(-1, keepdims=True)) @ v
        x = x + a.transpose(1, 0, 2).reshape(T, d) @ W[p + "wo"].T
        x = x + np.maximum(rmsn(x, sd[p + "n2"]) @ W[p + "w1"].T, 0) @ W[p + "w2"].T
    return rmsn(x, sd["nf"]) @ W["tok"].T


def gen(fn, prompt):
    ids = enc(prompt)
    for _ in range(14):
        n = int(np.argmax(fn(ids)[-1][:PAD]))
        ids.append(n)
        if n == 0:
            break
    return dec(ids[len(enc(prompt)):]).strip()


tf = lambda ids: net(torch.tensor([ids]))[0].detach().numpy()
tests = ["ln 7.30=", "lg 250=", "l7 4.00=", "sq 12.5=", "ex -0.85=", "2^x=9.00 x=", "3x+5=20 x=", "7x-4=24 x=", "355/113=", "123+456=", "50-72=", "12*34="]
print("\nprompt       float model   int8 (what the board runs)")
agree = 0
for t in tests:
    a, b = gen(tf, t), gen(run_int8, t)
    if kind_of(t) in ("+", "-", "*"):            # + - * answers are written backwards
        a, b = unrev(a), unrev(b)
    agree += a == b
    print(f"{t:12} {a:12}  {b}")
print(f"int8 matched the float model on {agree}/{len(tests)} questions")
