"""How well can result be predicted from the TRUE (id1, id2) pair alone, on unseen pairs?
This is the error floor of the matchup half of the problem (perfect image classifier)."""
import sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

R = "data/cs-3780-5780-fa-26-the-pokewar/data/data/"
tr = pd.read_csv(R + "train.csv").dropna()
a = torch.tensor(tr.pokemon_id1.to_numpy(int) - 1)
b = torch.tensor(tr.pokemon_id2.to_numpy(int) - 1)
y = torch.tensor(tr.result.to_numpy(np.float32))
g = torch.Generator().manual_seed(0)
perm = torch.randperm(len(y), generator=g)
nv = len(y) // 5
vi, ti = perm[:nv], perm[nv:]
dev = "mps" if torch.backends.mps.is_available() else "cpu"
a, b, y = a.to(dev), b.to(dev), y.to(dev)
N = 1025


class BT(nn.Module):
    def __init__(s):
        super().__init__(); s.s = nn.Embedding(N, 1); nn.init.zeros_(s.s.weight)
    def forward(s, a, b): return (s.s(a) - s.s(b)).squeeze(-1)


class Skew(nn.Module):
    def __init__(s, d=32):
        super().__init__(); s.s = nn.Embedding(N, 1); s.u = nn.Embedding(N, d); s.M = nn.Parameter(torch.randn(d, d) * 0.1)
        nn.init.zeros_(s.s.weight); nn.init.normal_(s.u.weight, std=0.1)
    def forward(s, a, b):
        W = s.M - s.M.T
        return (s.s(a) - s.s(b)).squeeze(-1) + ((s.u(a) @ W) * s.u(b)).sum(-1)


class MLP(nn.Module):
    def __init__(s, d=64, h=512, anti=True, drop=0.0):
        super().__init__(); s.anti = anti; s.e = nn.Embedding(N, d); nn.init.normal_(s.e.weight, std=0.1)
        s.g = nn.Sequential(nn.Linear(2 * d, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, h), nn.GELU(), nn.Dropout(drop),
                            nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
    def forward(s, a, b):
        ea, eb = s.e(a), s.e(b)
        f = s.g(torch.cat([ea, eb], -1)).squeeze(-1)
        if s.anti: f = f - s.g(torch.cat([eb, ea], -1)).squeeze(-1)
        return f


def run(name, model, epochs=150, lr=2e-3, wd=1e-4, bs=2048, loss_kind="bce"):
    model = model.to(dev)
    emb = [p for n, p in model.named_parameters() if n.split(".")[0] in ("e", "s", "u")]
    rest = [p for n, p in model.named_parameters() if n.split(".")[0] not in ("e", "s", "u")]
    opt = torch.optim.AdamW([dict(params=emb, weight_decay=wd), dict(params=rest, weight_decay=wd)], lr=lr)
    steps = epochs * (len(ti) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    t0 = time.time(); best = (9, 9, 0)
    for ep in range(epochs):
        model.train()
        p = ti[torch.randperm(len(ti))].to(dev)
        for k in range(len(ti) // bs):
            idx = p[k * bs:(k + 1) * bs]
            lg = model(a[idx], b[idx])
            loss = F.binary_cross_entropy_with_logits(lg, y[idx] / 10) if loss_kind == "bce" else F.mse_loss(torch.sigmoid(lg), y[idx] / 10) * 10
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (ep + 1) % 10 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                v = vi.to(dev); pr = 10 * torch.sigmoid(model(a[v], b[v]))
                rmse = ((pr - y[v]) ** 2).mean().sqrt().item(); mae = (pr - y[v]).abs().mean().item()
                t = ti[:nv].to(dev); prt = 10 * torch.sigmoid(model(a[t], b[t])); trm = ((prt - y[t]) ** 2).mean().sqrt().item()
            if rmse < best[0]: best = (rmse, mae, ep + 1)
            print(f"  {name} ep {ep+1:3d} val rmse {rmse:.4f} mae {mae:.4f} | train rmse {trm:.4f} | {time.time()-t0:.0f}s", flush=True)
    print(f"== {name}: best val rmse {best[0]:.4f} mae {best[1]:.4f} @ep{best[2]}", flush=True)


print(f"labeled rows {len(y)} train {len(ti)} val {len(vi)} dev {dev}")
which = sys.argv[1:] or ["bt", "skew", "mlp", "mlp_noanti"]
if "bt" in which: run("BT", BT(), epochs=40, lr=0.05, wd=0)
if "skew" in which: run("Skew32", Skew(32), epochs=80, lr=5e-3, wd=1e-3)
if "mlp" in which: run("MLP-anti d64", MLP(64, 512, True), epochs=120)
if "mlp_noanti" in which: run("MLP-noanti d64", MLP(64, 512, False), epochs=120)
if "mlp_mse" in which: run("MLP-anti d64 mse", MLP(64, 512, True), epochs=120, loss_kind="mse")
if "mlp_big" in which: run("MLP-anti d128 drop", MLP(128, 1024, True, 0.1), epochs=150, wd=1e-3)
