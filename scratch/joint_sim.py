"""Simulate unlabeled-row joint inference on fold-0 validation rows (true ids known).
usage: PYTHONPATH=. .venv/bin/python scratch/joint_sim.py r18_e30 wrn16-8_e30"""
import sys, itertools
import numpy as np
from pokewar import combine, jointinfer, NUM_POKEMON
from pokewar.data import load, image_folds, row_split
from pokewar.pipeline import ensemble_logits

d = load("artifacts/pokewar.npz")
lab = d["train_label"].astype(np.int64)
logits = ensemble_logits("runs_local", sys.argv[1:], "train")
val_img = image_folds(d["train_label"]) == 0
T = combine.fit_temperature(logits[val_img], lab[val_img])
score = np.load("runs_local/e2e_r18_base/score_matrix.npy")
labeled, val_rows = row_split(d, 0)
fit_rows = labeled & ~val_rows
A, B = d["train_a"][val_rows], d["train_b"][val_rows]
imgs = np.unique(np.r_[A, B])
remap = np.full(len(lab), -1); remap[imgs] = np.arange(len(imgs))
post = combine.softmax(logits[imgs], T)
truth = lab[imgs]
print("images", len(imgs), "rows", len(A), "rows per image", 2 * len(A) / len(imgs))
print("classifier acc", (post.argmax(-1) == truth).mean())
allowed = combine.allowed_pairs(NUM_POKEMON, lab[d["train_a"][fit_rows]], lab[d["train_b"][fit_rows]])
y = d["train_y"][val_rows]
for sigma, eps in itertools.product([0.2, 0.35, 0.6], [0.05, 0.2]):
    cand, q = jointinfer.infer(post, remap[A], remap[B], y, score, allowed, sigma=sigma, eps=eps)
    pred = cand[np.arange(len(cand)), q.argmax(-1)]
    conf = q.max(-1)
    hi = conf > 0.95
    print(f"sigma {sigma} eps {eps}: acc {(pred == truth).mean():.4f} | conf>.95 frac {hi.mean():.3f} acc {(pred == truth)[hi].mean():.4f}")
