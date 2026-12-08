"""Is the result matrix low-rank antisymmetric in logit space?  z = s_a - s_b + sum_k (p_ak q_bk - q_ak p_bk)"""
import sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pokewar import data

d = data.load("artifacts/pokewar.npz")
lab = d["train_label"].astype(np.int64); L = lab[d["train_a"]] >= 0
a, b, y = lab[d["train_a"]][L], lab[d["train_b"]][L], d["train_y"][L]
perm = np.random.default_rng(0).permutation(len(y)); vi, ti = perm[:len(y) // 5], perm[len(y) // 5:]
dev = "mps"
A, B, Y = (torch.as_tensor(v, device=dev) for v in (a, b, y / 10))
ti_t, vi_t = torch.as_tensor(ti, device=dev), torch.as_tensor(vi, device=dev)


class Skew(nn.Module):
    def __init__(s, k, scale=1.0):
        super().__init__()
        s.s = nn.Embedding(1025, 1); s.p = nn.Embedding(1025, k); s.q = nn.Embedding(1025, k)
        nn.init.zeros_(s.s.weight); nn.init.normal_(s.p.weight, std=scale / k ** 0.25); nn.init.normal_(s.q.weight, std=scale / k ** 0.25)
    def forward(s, a, b):
        return (s.s(a) - s.s(b)).squeeze(-1) + (s.p(a) * s.q(b)).sum(-1) - (s.q(a) * s.p(b)).sum(-1)


def run(k, epochs=400, lr=0.01, wd=0.0, bs=4096):
    torch.manual_seed(0)
    m = Skew(k).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * (len(ti) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    t0 = time.time(); best = 9
    for ep in range(epochs):
        m.train(); p = ti_t[torch.randperm(len(ti), device=dev)]
        for i in range(len(ti) // bs):
            idx = p[i * bs:(i + 1) * bs]
            loss = F.binary_cross_entropy_with_logits(m(A[idx], B[idx]), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (ep + 1) % 50 == 0:
            m.eval()
            with torch.no_grad():
                rv = ((torch.sigmoid(m(A[vi_t], B[vi_t])) - Y[vi_t]) ** 2).mean().sqrt().item() * 10
                rt = ((torch.sigmoid(m(A[ti_t[:30000]], B[ti_t[:30000]])) - Y[ti_t[:30000]]) ** 2).mean().sqrt().item() * 10
            best = min(best, rv)
            print(f"  k={k} wd={wd} ep {ep+1} val {rv:.4f} train {rt:.4f} {time.time()-t0:.0f}s", flush=True)
    print(f"== k={k} wd={wd} lr={lr}: best val rmse {best:.4f}", flush=True)


for spec in sys.argv[1:]:
    k, wd = spec.split(",")
    run(int(k), wd=float(wd))
