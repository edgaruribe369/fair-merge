# Copyright 2026 Edgar Uribe
# SPDX-License-Identifier: Apache-2.0
"""Small tests without any download. Run: python tests/test_fair_merge.py   (under a minute)"""
import itertools, os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from fair_merge import GRID, around, fair, merge

def neighbors(x, p, low, n=3):
    """n grid numbers on each side of x (x lies on the grid)"""
    out = [x]
    for sign in (1, -1):
        y = x.clone()
        for _ in range(n): t = y + sign * (y.abs() * 1e-5 + low / 4); lo, hi = around(t, p, low); y = hi if sign > 0 else lo; out.append(y)
    return out

def test_best_of_all():
    """The theorem, by trying everything: no other choice of grid numbers with the same share of the change has less noise."""
    torch.manual_seed(0); worst = 0
    for trial in range(60):
        g = (torch.randn(5) * 0.05).to(torch.bfloat16).float(); L = torch.randn(5) * 0.05 * 10**float(torch.rand(1) * 2 - 3.5)
        x = fair(g[:, None], L[:, None], torch.bfloat16).float()[:, 0]; d = (x - g).double(); share = float((d * L).sum()); noise = float(((d - L)**2).sum())
        for c in itertools.product(range(7), repeat=5):
            N = [neighbors(g[i], 8, 2.0**-120) for i in range(5)] if c == (0,) * 5 else N
            e = torch.stack([N[i][c[i]] for i in range(5)]).double() - g.double()
            if abs(float((e * L).sum()) - share) <= 1e-12 * max(1e-30, float((L * L).sum())) and float(((e - L)**2).sum()) < noise * (1 - 1e-9): worst += 1
    assert worst == 0, worst; print("theorem: 60 columns, 16,807 choices each, nothing beats the fair merge")

def test_everything_arrives():
    torch.manual_seed(1); g = (torch.randn(2000, 64) * 0.03).to(torch.bfloat16).float(); B, A = torch.randn(2000, 4), torch.randn(4, 64)
    for size in (0.01, 0.1, 1.0):
        L = B @ A; step = 2.0**(torch.floor(torch.log2(g.abs().clamp_min(1e-30))) - 7); L = L * size * float((step**2).mean().sqrt() / (L**2).mean().sqrt()); row = []
        for rule in ("nearest", "random", "fair"): d = merge(g, L, rule, "bf16").double() - g.double(); row += [float((d * L).sum() / (L.double()**2).sum()), float(((d - L)**2).sum() / (L.double()**2).sum())]
        print(f"change of {size:5.2f} steps | nearest: {row[0]:6.1%} arrives, noise {row[1]:6.2f} | random: {row[2]:6.1%}, {row[3]:6.2f} | fair: {row[4]:6.1%}, {row[5]:6.2f}")
        assert abs(row[4] - 1) < 0.02 and row[5] < row[3]

def test_same_grid():
    """Our own rounding agrees with the one in torch, and numbers on the grid stay where they are."""
    y = torch.randn(200000) * 0.03
    for name, (p, low, dtype) in GRID.items():
        lo, hi = around(y, p, low); x = y.to(dtype).float(); assert bool(((x == lo) | (x == hi)).all()) and bool((lo <= y).all()) and bool((y <= hi).all()); a, b = around(x, p, low); assert bool((a == x).all()) and bool((b == x).all())
    print("grid: 200,000 numbers in bf16 and fp16 agree with torch")

if __name__ == "__main__": test_same_grid(); test_everything_arrives(); test_best_of_all()
