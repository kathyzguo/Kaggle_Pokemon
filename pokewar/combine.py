"""Turn classifier posteriors + the matchup score matrix into result predictions.

A row's two pokemon are uncertain, so its result is a mixture over id pairs:
  P(result) = sum_ij p_a(i) p_b(j) delta(F[i, j])
The mean of that mixture minimizes squared error, its median minimizes absolute error.
"""
import numpy as np
import torch
import torch.nn.functional as F_


def fit_temperature(logits, labels):
    """Scalar T minimizing NLL of softmax(logits / T)."""
    logits = torch.as_tensor(np.asarray(logits, dtype=np.float32))
    labels = torch.as_tensor(np.asarray(labels, dtype=np.int64))
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=50)

    def closure():
        opt.zero_grad()
        loss = F_.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())


def softmax(logits, T=1.0):
    z = np.asarray(logits, dtype=np.float32) / T
    z -= z.max(-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(-1, keepdims=True)


def expected_score(pa, pb, score):
    """pa, pb: [R, N] posteriors of each row's two images; score: [N, N]. Returns [R]."""
    out = np.empty(len(pa), dtype=np.float32)
    for k in range(0, len(pa), 8192):
        out[k:k + 8192] = ((pa[k:k + 8192] @ score) * pb[k:k + 8192]).sum(-1)
    return out


def constrained_expected_score(pa, pb, score, allowed, k=48, chunk=4096):
    """Posterior mean over each row's top-k x top-k id pairs, restricted to allowed[i, j].

    Every row of the dataset is a distinct pair with id1 < id2, and test pairs never repeat a
    train pair, so `allowed` zeroes i >= j and pairs already used elsewhere. Rows whose top-k
    candidates are all disallowed fall back to the unrestricted mixture.
    """
    out = np.empty(len(pa), dtype=np.float32)
    for s in range(0, len(pa), chunk):
        a, b = pa[s:s + chunk], pb[s:s + chunk]
        ia = np.argpartition(-a, k, -1)[:, :k]
        ib = np.argpartition(-b, k, -1)[:, :k]
        w = np.take_along_axis(a, ia, -1)[:, :, None] * np.take_along_axis(b, ib, -1)[:, None, :]
        vals = score[ia[:, :, None], ib[:, None, :]]
        wm = w * allowed[ia[:, :, None], ib[:, None, :]]
        tot = wm.sum((1, 2))
        empty = tot <= 0
        wm[empty], tot[empty] = w[empty], w[empty].sum((1, 2))
        out[s:s + chunk] = (wm * vals).sum((1, 2)) / tot
    return out


def allowed_pairs(n, used_a=(), used_b=()):
    """[n, n] bool: i < j and (i, j) not among the given used pairs."""
    allowed = np.triu(np.ones((n, n), bool), 1)
    allowed[np.asarray(used_a, np.int64), np.asarray(used_b, np.int64)] = False
    return allowed


def median_score(pa, pb, score, k=8):
    """Weighted median of the mixture, using each image's top-k ids."""
    ia = np.argsort(-pa, -1)[:, :k]
    ib = np.argsort(-pb, -1)[:, :k]
    wa = np.take_along_axis(pa, ia, -1)
    wb = np.take_along_axis(pb, ib, -1)
    vals = score[ia[:, :, None], ib[:, None, :]].reshape(len(pa), -1)
    w = (wa[:, :, None] * wb[:, None, :]).reshape(len(pa), -1)
    order = np.argsort(vals, -1)
    vals, w = np.take_along_axis(vals, order, -1), np.take_along_axis(w, order, -1)
    cum = np.cumsum(w, -1)
    pick = (cum >= cum[:, -1:] / 2).argmax(-1)
    return vals[np.arange(len(pa)), pick]
