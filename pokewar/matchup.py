"""Matchup model: (pokemon a, pokemon b) -> result in [0, 10], for pairs never seen in training.

The data is antisymmetric (result(a, b) = 10 - result(b, a)), so the logit is built as
g(a, b) - g(b, a). Everything is learned from id embeddings: this is matrix completion on
the 1025 x 1025 result matrix.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import NUM_POKEMON

DEFAULTS = dict(
    dim=64, hidden=512, layers=3, dropout=0.0, emb_dropout=0.0,
    bilinear=0, bilinear_rank=8,   # extra "a attacks b" bilinear channels fed to the MLP
    epochs=120, bs=2048, lr=2e-3, wd=1e-4, emb_wd=None, loss="bce", seed=0,
)


class Matchup(nn.Module):
    def __init__(self, dim, hidden, layers, dropout, emb_dropout, bilinear, bilinear_rank, **_):
        super().__init__()
        self.emb = nn.Embedding(NUM_POKEMON, dim)
        nn.init.normal_(self.emb.weight, std=0.1)
        self.emb_drop = nn.Dropout(emb_dropout)
        self.k, self.r = bilinear, bilinear_rank
        if bilinear:
            self.att = nn.Linear(dim, bilinear * bilinear_rank)
            self.dfn = nn.Linear(dim, bilinear * bilinear_rank)
        mods, c = [], 2 * dim + 2 * bilinear
        for _ in range(layers):
            mods += [nn.Linear(c, hidden), nn.GELU(), nn.Dropout(dropout)]
            c = hidden
        self.mlp = nn.Sequential(*mods, nn.Linear(c, 1))

    def _g(self, ea, eb, cab, cba):
        return self.mlp(torch.cat([ea, eb, cab, cba], -1)).squeeze(-1)

    def _channels(self, ea, eb):
        if not self.k:
            return ea[..., :0]
        shape = ea.shape[:-1] + (self.k, self.r)
        return (self.att(ea).view(shape) * self.dfn(eb).view(shape)).sum(-1)

    def logit_from_emb(self, ea, eb):
        cab, cba = self._channels(ea, eb), self._channels(eb, ea)
        return self._g(ea, eb, cab, cba) - self._g(eb, ea, cba, cab)

    def forward(self, a, b):
        return self.logit_from_emb(self.emb_drop(self.emb(a)), self.emb_drop(self.emb(b)))

    @torch.no_grad()
    def score_matrix(self):
        """[N, N] predicted result for every ordered pair, in [0, 10]."""
        self.eval()
        e = self.emb.weight
        rows = [10 * torch.sigmoid(self.logit_from_emb(e[i:i + 1].expand(NUM_POKEMON, -1), e))
                for i in range(NUM_POKEMON)]
        return torch.stack(rows)


def fit(a, b, y, cfg, w=None, val=None, log_every=0):
    """a, b: int arrays of pokemon ids (0-based); y: result in [0, 10]; w: optional row weights.
    val: optional (a, b, y) for monitoring. Returns (model, history)."""
    cfg = {**DEFAULTS, **cfg}
    torch.manual_seed(cfg["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    t = lambda v, dt: torch.as_tensor(np.asarray(v), dtype=dt, device=dev)
    a, b, y = t(a, torch.long), t(b, torch.long), t(y, torch.float32) / 10
    w = torch.ones_like(y) if w is None else t(w, torch.float32)
    model = Matchup(**cfg).to(dev)
    emb_wd = cfg["wd"] if cfg["emb_wd"] is None else cfg["emb_wd"]
    opt = torch.optim.AdamW([
        dict(params=[model.emb.weight], weight_decay=emb_wd),
        dict(params=[p for n, p in model.named_parameters() if n != "emb.weight"], weight_decay=cfg["wd"]),
    ], lr=cfg["lr"])
    bs, N = cfg["bs"], len(y)
    steps = cfg["epochs"] * (N // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=steps, pct_start=0.1)
    history = []
    for ep in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(N, device=dev)
        for k in range(N // bs):
            idx = perm[k * bs:(k + 1) * bs]
            logit = model(a[idx], b[idx])
            if cfg["loss"] == "bce":
                loss = F.binary_cross_entropy_with_logits(logit, y[idx], weight=w[idx])
            else:
                loss = ((torch.sigmoid(logit) - y[idx]) ** 2 * w[idx]).mean() * 10
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
        if val is not None and log_every and ((ep + 1) % log_every == 0 or ep == cfg["epochs"] - 1):
            m = evaluate(model, *val)
            history.append(dict(epoch=ep + 1, **m))
            print(f"  ep {ep + 1:3d} val rmse {m['rmse']:.4f} mae {m['mae']:.4f}", flush=True)
    return model, history


@torch.no_grad()
def predict(model, a, b):
    model.eval()
    dev = model.emb.weight.device
    a, b = torch.as_tensor(np.asarray(a), dtype=torch.long, device=dev), torch.as_tensor(np.asarray(b), dtype=torch.long, device=dev)
    return (10 * torch.sigmoid(model(a, b))).cpu().numpy()


def metrics(pred, y):
    return dict(rmse=float(np.sqrt(np.mean((pred - y) ** 2))), mae=float(np.mean(np.abs(pred - y))))


def evaluate(model, a, b, y):
    return metrics(predict(model, a, b), np.asarray(y, dtype=np.float32))


def holdout_eval(d, cfg, n_ens=1, holdout_seed=0):
    """Matchup-only benchmark on TRUE ids: fit on 80% of the labeled rows, score the other 20%."""
    lab = d["train_label"].astype(np.int64)
    labeled = lab[d["train_a"]] >= 0
    a, b, y = lab[d["train_a"]][labeled], lab[d["train_b"]][labeled], d["train_y"][labeled]
    perm = np.random.default_rng(holdout_seed).permutation(len(y))
    vi, ti = perm[:len(y) // 5], perm[len(y) // 5:]
    preds = []
    for seed in range(n_ens):
        model, _ = fit(a[ti], b[ti], y[ti], {**cfg, "seed": seed})
        preds.append(predict(model, a[vi], b[vi]))
    single, ens = metrics(preds[0], y[vi]), metrics(np.mean(preds, 0), y[vi])
    train = evaluate(model, a[ti[:len(vi)]], b[ti[:len(vi)]], y[ti[:len(vi)]])
    return dict(rmse=single["rmse"], mae=single["mae"], ens_rmse=ens["rmse"], ens_mae=ens["mae"],
                train_rmse=train["rmse"])
