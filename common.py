"""Shared bits: the character set, the math practice-question maker, and batch building."""
import math
import random

CHARS = "\n =+-*/^.0123456789lngsqex"
PAD = len(CHARS)                    # padding id
V = len(CHARS) + 1
BLOCK = 40                          # how many characters the model sees at once
STOI = {c: i for i, c in enumerate(CHARS)}


def enc(s):
    return [STOI[c] for c in s]


def dec(ids):
    return "".join(CHARS[i] for i in ids if i < len(CHARS))


def _num(r):
    j = r.randint(0, 3)               # decimals
    m = r.randint(100, 999)           # 3 significant digits
    s = f"{m / 10 ** j:.{j}f}"
    return float(s), s


def rev_int(v):
    """Write a whole number with its digits backwards (579 -> '975', -44 -> '-44'). Small models add much
    better when they produce the LAST digit first, like doing carries by hand."""
    s = str(abs(v))[::-1]
    return ("-" if v < 0 else "") + s


def unrev(s):
    """Undo rev_int for display."""
    return ("-" if s.startswith("-") else "") + s.lstrip("-")[::-1]


def kind_of(p):
    """Which kind of question a prompt is."""
    if p[:2] in ("ln", "lg", "sq", "ex"):
        return p[:2]
    if p[0] == "l":
        return "lb"                   # log with base 2..9
    if "^" in p:
        return "a^x"
    if "x" in p:
        return "lin"
    if "/" in p:
        return "div"
    return "+" if "+" in p else "*" if "*" in p else "-"


def make_sample(r):
    """One practice question. Returns (prompt_text, answer_text). The answer starts right after the prompt."""
    t = r.random()
    if t < 0.10:
        x, s = _num(r)
        return f"ln {s}=", f"{math.log(x):.3f}\n"
    if t < 0.18:
        x, s = _num(r)
        return f"lg {s}=", f"{math.log10(x):.3f}\n"
    if t < 0.26:
        x, s = _num(r)
        return f"sq {s}=", f"{math.sqrt(x):.3f}\n"
    if t < 0.43:                      # log with base b: log_b(x)
        b = r.randint(2, 9)
        x, s = _num(r)
        return f"l{b} {s}=", f"{math.log(x) / math.log(b):.3f}\n"
    if t < 0.51:                      # solve b^x = n for x
        b = r.randint(2, 9)
        x, s = _num(r)
        return f"{b}^x={s} x=", f"{math.log(x) / math.log(b):.3f}\n"
    if t < 0.63:                      # e^x
        x = round(r.randint(-500, 500) / 100, 2) + 0.0
        return f"ex {x:.2f}=", f"{math.exp(x):.4f}\n"
    if t < 0.75:                      # solve a x +/- b = c
        a, x, b = r.randint(2, 9), r.randint(-20, 20), r.randint(1, 50)
        if r.random() < 0.5:
            return f"{a}x+{b}={a * x + b} x=", f"{x}\n"
        return f"{a}x-{b}={a * x - b} x=", f"{x}\n"
    if t < 0.87:
        a, b = r.randint(1, 999), r.randint(1, 99)
        return f"{a}/{b}=", f"{a / b:.3f}\n"
    if t < 0.92:
        a, b = r.randint(0, 999), r.randint(0, 999)
        return f"{a}+{b}=", rev_int(a + b) + "\n"
    if t < 0.97:
        a, b = r.randint(0, 999), r.randint(0, 999)
        return f"{a}-{b}=", rev_int(a - b) + "\n"
    a, b = r.randint(0, 99), r.randint(0, 99)
    return f"{a}*{b}=", rev_int(a * b) + "\n"


def make_batch(r, rows):
    """Pack questions into rows of BLOCK+1 chars. Returns x, y, mask (python lists)."""
    X, Y, M = [], [], []
    for _ in range(rows):
        ids, m = [], []
        while True:
            p, a = make_sample(r)
            if len(ids) + len(p) + len(a) > BLOCK + 1:
                break
            ids += enc(p + a)
            m += [0] * len(p) + [1] * len(a)
        pad = BLOCK + 1 - len(ids)
        ids += [PAD] * pad
        m += [0] * pad
        X.append(ids[:-1])
        Y.append(ids[1:])
        M.append(m[1:])      # train only on answer characters
    return X, Y, M
