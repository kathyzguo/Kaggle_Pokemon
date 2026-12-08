"""Identify images in rows whose result y is known but whose ids are not (the unlabeled train rows).

Each image's id posterior starts from the classifier and is refined by loopy belief propagation
over the rows it appears in: a row (u, v, y) favours id pairs (i, j) with i < j, an unused pair,
and a predicted result F[i, j] close to y. Candidates are restricted to each image's top-K ids.
"""
import numpy as np


def _row_lik(y, F_vals, sigma, eps):
    """Robust likelihood of observed y given predicted results: Gaussian core + uniform outliers."""
    return (1 - eps) * np.exp(-0.5 * ((y - F_vals) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi)) + eps / 10


def infer(post, rows_a, rows_b, y, score, allowed, k=12, sigma=0.35, eps=0.1, iters=10, damping=0.5):
    """post: [n_img, N] classifier posteriors (already temperature-calibrated).
    rows_a/rows_b: image index per row (into post); y: result per row.
    Returns (cand [n_img, k] candidate ids, q [n_img, k] refined posteriors)."""
    cand = np.argpartition(-post, k, -1)[:, :k]
    prior = np.take_along_axis(post, cand, -1)
    prior = prior / prior.sum(-1, keepdims=True)
    ca, cb = cand[rows_a], cand[rows_b]                                   # [R, k]
    pair = allowed[ca[:, :, None], cb[:, None, :]]                         # [R, k, k]
    lik = _row_lik(y[:, None, None], score[ca[:, :, None], cb[:, None, :]], sigma, eps) * pair

    # messages row -> image, log domain, init uniform
    m_a = np.zeros((len(y), k)); m_b = np.zeros((len(y), k))
    log_prior = np.log(prior + 1e-12)
    for _ in range(iters):
        belief = log_prior.copy()
        np.add.at(belief, rows_a, m_a); np.add.at(belief, rows_b, m_b)
        # cavity: remove this row's own message
        cav_a = belief[rows_a] - m_a; cav_b = belief[rows_b] - m_b
        qa = np.exp(cav_a - cav_a.max(-1, keepdims=True)); qa /= qa.sum(-1, keepdims=True)
        qb = np.exp(cav_b - cav_b.max(-1, keepdims=True)); qb /= qb.sum(-1, keepdims=True)
        new_a = np.log(np.einsum("rij,rj->ri", lik, qb) + 1e-30)
        new_b = np.log(np.einsum("rij,ri->rj", lik, qa) + 1e-30)
        new_a -= new_a.max(-1, keepdims=True); new_b -= new_b.max(-1, keepdims=True)
        m_a = damping * m_a + (1 - damping) * new_a
        m_b = damping * m_b + (1 - damping) * new_b
    belief = log_prior.copy()
    np.add.at(belief, rows_a, m_a); np.add.at(belief, rows_b, m_b)
    q = np.exp(belief - belief.max(-1, keepdims=True))
    return cand, q / q.sum(-1, keepdims=True)
