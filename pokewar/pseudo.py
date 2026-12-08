"""Pseudo-labels for the classifier and extra rows for the matchup model.

- unlabeled train images: joint inference over the unlabeled rows (whose results are known)
- test images: confident classifier predictions
- unlabeled rows whose two images are both confidently identified become matchup training rows

Output npz (consumed by classifier.train via cfg["pseudo"] and by pipeline.run via cfg["pseudo"]):
  train_idx, train_lab   unlabeled train images and their pseudo ids
  test_idx, test_lab     test images and their pseudo ids
  unl_rows, unl_a, unl_b, unl_w   unlabeled row index, pseudo ids, confidence weight
"""
import json
import os

import numpy as np

from . import NUM_POKEMON, combine, jointinfer
from .data import image_folds, load, row_split
from .pipeline import ensemble_logits, fit_score_matrix

DEFAULTS = dict(
    classifiers=[], val_fold=0, temperature=None,
    matchup={}, matchup_ens=3,
    unl_conf=0.9, test_conf=0.97, row_conf=0.9,
    k=12, sigma=0.35, eps=0.1,
)


def make(cfg, data_path, runs_dir, out_path):
    cfg = {**DEFAULTS, **cfg}
    d = load(data_path)
    lab = d["train_label"].astype(np.int64)
    A, B, y = d["train_a"], d["train_b"], d["train_y"]

    logits = ensemble_logits(runs_dir, cfg["classifiers"], "train")
    T = cfg["temperature"]
    if cfg["val_fold"] >= 0:
        val_img = image_folds(d["train_label"]) == cfg["val_fold"]
        T = combine.fit_temperature(logits[val_img], lab[val_img])

    labeled, val_rows = row_split(d, cfg["val_fold"])
    fit_rows = labeled & ~val_rows
    score = fit_score_matrix(lab[A[fit_rows]], lab[B[fit_rows]], y[fit_rows], cfg["matchup"], cfg["matchup_ens"])

    unl_rows = np.flatnonzero(~labeled)
    unl_imgs = np.flatnonzero(lab < 0)
    remap = np.full(len(lab), -1)
    remap[unl_imgs] = np.arange(len(unl_imgs))
    post = combine.softmax(logits[unl_imgs], T)
    del logits
    allowed = combine.allowed_pairs(NUM_POKEMON, lab[A[labeled]], lab[B[labeled]])
    cand, q = jointinfer.infer(post, remap[A[unl_rows]], remap[B[unl_rows]], y[unl_rows], score, allowed,
                               k=cfg["k"], sigma=cfg["sigma"], eps=cfg["eps"])
    pid = cand[np.arange(len(cand)), q.argmax(-1)]
    conf = q.max(-1)
    keep = conf > cfg["unl_conf"]

    ia, ib = pid[remap[A[unl_rows]]], pid[remap[B[unl_rows]]]
    w = conf[remap[A[unl_rows]]] * conf[remap[B[unl_rows]]]
    row_keep = (w > cfg["row_conf"]) & (ia < ib)

    te = combine.softmax(ensemble_logits(runs_dir, cfg["classifiers"], "test"), T)
    te_conf, te_lab = te.max(-1), te.argmax(-1)
    te_keep = te_conf > cfg["test_conf"]

    np.savez(out_path, train_idx=unl_imgs[keep], train_lab=pid[keep],
             test_idx=np.flatnonzero(te_keep), test_lab=te_lab[te_keep],
             unl_rows=unl_rows[row_keep], unl_a=ia[row_keep], unl_b=ib[row_keep], unl_w=w[row_keep],
             score=score.astype(np.float32))
    stats = dict(name=cfg.get("name"), temperature=T,
                 unl_imgs=len(unl_imgs), unl_kept=int(keep.sum()), unl_mean_conf=float(conf.mean()),
                 cls_only_agree=float((post.argmax(-1) == pid).mean()),
                 test_kept=int(te_keep.sum()), test_frac=float(te_keep.mean()),
                 unl_rows_kept=int(row_keep.sum()), unl_rows=len(unl_rows),
                 class_count_min=int(np.bincount(pid, minlength=NUM_POKEMON).min()),
                 class_count_max=int(np.bincount(pid, minlength=NUM_POKEMON).max()))
    with open(out_path.replace(".npz", ".json"), "w") as f:
        json.dump(dict(cfg=cfg, stats=stats), f, indent=1)
    print("RESULT", json.dumps(stats), flush=True)
    return stats
