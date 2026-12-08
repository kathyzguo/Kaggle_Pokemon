"""End to end: classifier logits + matchup model -> validation metrics and test predictions.

Validation rows are the labeled rows whose two images are both in the classifier's held-out
image fold; the matchup model does not train on them. That mirrors the test set.
"""
import json
import os

import numpy as np

from . import NUM_POKEMON, combine, matchup
from .data import image_folds, load, row_split

DEFAULTS = dict(
    classifiers=[],        # run names whose logits are ensembled (mean log-probability)
    val_fold=0,            # must match the classifiers' val_fold; -1 = no validation
    temperature=None,      # required when val_fold == -1
    matchup={}, matchup_ens=3,
    pseudo=None,           # pseudo.make output: adds confidently identified unlabeled rows to the matchup fit
    pseudo_rows=True,
    submit=False,          # also predict the test set and write a submission
)


def log_softmax(x):
    x = x.astype(np.float32)
    x -= x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def ensemble_logits(runs_dir, names, which):
    acc = None
    for n in names:
        lp = log_softmax(np.load(os.path.join(runs_dir, n, f"logits_{which}.npy")))
        acc = lp if acc is None else acc + lp
    return acc / len(names)


def fit_score_matrix(a, b, y, cfg, n_ens, w=None):
    mats = []
    for seed in range(n_ens):
        model, _ = matchup.fit(a, b, y, {**cfg, "seed": seed}, w=w)
        mats.append(model.score_matrix().cpu().numpy())
    return np.mean(mats, 0)


def run(cfg, data_path, runs_dir, out_dir):
    cfg = {**DEFAULTS, **cfg}
    os.makedirs(out_dir, exist_ok=True)
    d = load(data_path)
    lab = d["train_label"].astype(np.int64)
    a_img, b_img, y = d["train_a"], d["train_b"], d["train_y"]
    result = dict(name=cfg.get("name"))

    logits = ensemble_logits(runs_dir, cfg["classifiers"], "train")
    T = cfg["temperature"]
    if cfg["val_fold"] >= 0:
        val_img = image_folds(d["train_label"]) == cfg["val_fold"]
        T = combine.fit_temperature(logits[val_img], lab[val_img])
        p_val = combine.softmax(logits[val_img], T)
        result.update(cls_acc=float((p_val.argmax(-1) == lab[val_img]).mean()),
                      cls_nll=float(-np.log(p_val[np.arange(len(p_val)), lab[val_img]] + 1e-12).mean()))
    result["temperature"] = T
    post = combine.softmax(logits, T)
    del logits

    labeled, val_rows = row_split(d, cfg["val_fold"])
    fit_rows = labeled & ~val_rows
    fa, fb, fy, fw = lab[a_img[fit_rows]], lab[b_img[fit_rows]], y[fit_rows], np.ones(fit_rows.sum(), np.float32)
    ua = ub = np.zeros(0, np.int64)
    if cfg["pseudo"]:
        with np.load(os.path.join(runs_dir, cfg["pseudo"])) as z:
            ua, ub = z["unl_a"], z["unl_b"]
            if cfg["pseudo_rows"]:
                fa, fb = np.r_[fa, ua], np.r_[fb, ub]
                fy, fw = np.r_[fy, y[z["unl_rows"]]], np.r_[fw, z["unl_w"]]
        result["pseudo_rows"] = len(ua)
    score = fit_score_matrix(fa, fb, fy, cfg["matchup"], cfg["matchup_ens"], w=fw)
    np.save(os.path.join(out_dir, "score_matrix.npy"), score.astype(np.float32))

    if val_rows.any():
        ta, tb, yv = lab[a_img[val_rows]], lab[b_img[val_rows]], y[val_rows]
        pa, pb = post[a_img[val_rows]], post[b_img[val_rows]]
        preds = dict(
            oracle_ids=score[ta, tb],                       # perfect classifier: matchup error only
            argmax_ids=score[pa.argmax(-1), pb.argmax(-1)],
            mix_mean=combine.expected_score(pa, pb, score),
            mix_median=combine.median_score(pa, pb, score),
            cons_mean=combine.constrained_expected_score(
                pa, pb, score, combine.allowed_pairs(NUM_POKEMON, np.r_[fa, ua], np.r_[fb, ub])),
        )
        result["val_rows"] = int(val_rows.sum())
        for k, p in preds.items():
            m = matchup.metrics(p, yv)
            result[f"{k}_rmse"], result[f"{k}_mae"] = m["rmse"], m["mae"]
        np.savez(os.path.join(out_dir, "val_preds.npz"), y=yv, **preds)

    if cfg["submit"]:
        post_te = combine.softmax(ensemble_logits(runs_dir, cfg["classifiers"], "test"), T)
        pa, pb = post_te[d["test_a"]], post_te[d["test_b"]]
        allowed = combine.allowed_pairs(NUM_POKEMON, np.r_[lab[a_img[labeled]], ua], np.r_[lab[b_img[labeled]], ub])
        for kind, p in (("cons", combine.constrained_expected_score(pa, pb, score, allowed)),
                        ("mean", combine.expected_score(pa, pb, score))):
            np.save(os.path.join(out_dir, f"pred_test_{kind}.npy"), p)
            with open(os.path.join(out_dir, f"submission_{kind}.csv"), "w") as f:
                f.write("row_id,result\n")
                f.writelines(f"test-{i:06d},{v:.6f}\n" for i, v in enumerate(np.clip(p, 0, 10)))

    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(dict(cfg=cfg, result=result), f, indent=1)
    print("RESULT", json.dumps(result), flush=True)
    return result
