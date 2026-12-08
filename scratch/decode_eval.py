"""Local end-to-end check of decoding variants on fold-0 validation rows.
usage: PYTHONPATH=. .venv/bin/python scratch/decode_eval.py r18_e30 wrn16-8_e30"""
import sys
import numpy as np
from pokewar import combine, matchup, NUM_POKEMON
from pokewar.data import load, image_folds, row_split
from pokewar.pipeline import ensemble_logits

d = load("artifacts/pokewar.npz")
lab = d["train_label"].astype(np.int64)
names = sys.argv[1:]
logits = ensemble_logits("runs_local", names, "train")
val_img = image_folds(d["train_label"]) == 0
T = combine.fit_temperature(logits[val_img], lab[val_img])
post = combine.softmax(logits, T)
print("classifiers", names, "T", round(T, 3), "val acc", (post[val_img].argmax(-1) == lab[val_img]).mean())
score = np.load("runs_local/e2e_r18_base/score_matrix.npy")
labeled, val_rows = row_split(d, 0)
fit_rows = labeled & ~val_rows
A, B = d["train_a"], d["train_b"]
ta, tb, y = lab[A[val_rows]], lab[B[val_rows]], d["train_y"][val_rows]
pa, pb = post[A[val_rows]], post[B[val_rows]]
rm = lambda p: float(np.sqrt(np.mean((p - y) ** 2)))
print("oracle", rm(score[ta, tb]))
print("mix_mean full", rm(combine.expected_score(pa, pb, score)))
free = np.ones((NUM_POKEMON, NUM_POKEMON), bool)
print("topk unconstrained", rm(combine.constrained_expected_score(pa, pb, score, free)))
ordered = np.triu(free, 1)
print("ordered only", rm(combine.constrained_expected_score(pa, pb, score, ordered)))
allowed = combine.allowed_pairs(NUM_POKEMON, lab[A[fit_rows]], lab[B[fit_rows]])
p = combine.constrained_expected_score(pa, pb, score, allowed)
print("ordered + unseen", rm(p))
right = (pa.argmax(-1) == ta) & (pb.argmax(-1) == tb)
print("frac rows both argmax right", right.mean(), "| rmse on those", float(np.sqrt(np.mean((p - y)[right] ** 2))),
      "| on rest", float(np.sqrt(np.mean((p - y)[~right] ** 2))))
