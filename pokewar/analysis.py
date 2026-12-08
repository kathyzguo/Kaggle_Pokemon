"""Checks of dataset structure that can be exploited at inference time."""
import numpy as np

from . import NUM_POKEMON
from .data import load
from .pipeline import ensemble_logits


def structure(cfg, data_path, runs_dir):
    """Using classifier argmax ids, test hypotheses about how rows were generated:
    id1 < id2 in every row, every pokemon pair used at most once, balanced classes."""
    d = load(data_path)
    lab = d["train_label"].astype(np.int64)
    tr = ensemble_logits(runs_dir, cfg["classifiers"], "train")
    te = ensemble_logits(runs_dir, cfg["classifiers"], "test")
    conf_tr, arg_tr = tr.max(-1), tr.argmax(-1)
    conf_te, arg_te = te.max(-1), te.argmax(-1)
    labeled = lab[d["train_a"]] >= 0
    key = lambda i, j: i * NUM_POKEMON + j
    known = np.unique(key(lab[d["train_a"]][labeled], lab[d["train_b"]][labeled]))
    out = dict(prior_pair_in_labeled=len(known) / (NUM_POKEMON * (NUM_POKEMON - 1) / 2))

    groups = dict(
        test=(arg_te[d["test_a"]], arg_te[d["test_b"]], np.minimum(conf_te[d["test_a"]], conf_te[d["test_b"]])),
        unlabeled=(arg_tr[d["train_a"]][~labeled], arg_tr[d["train_b"]][~labeled],
                   np.minimum(conf_tr[d["train_a"]], conf_tr[d["train_b"]])[~labeled]),
    )
    for name, (i, j, conf) in groups.items():
        sure = conf > np.log(0.95)                      # both images confidently identified
        k = key(i, j)
        out[f"{name}_rows"], out[f"{name}_sure_frac"] = len(i), float(sure.mean())
        out[f"{name}_ordered"], out[f"{name}_ordered_sure"] = float((i < j).mean()), float((i < j)[sure].mean())
        out[f"{name}_in_labeled"] = float(np.isin(k, known).mean())
        out[f"{name}_in_labeled_sure"] = float(np.isin(k[sure], known).mean())
        out[f"{name}_dup_pairs_sure"] = int(sure.sum() - len(np.unique(k[sure])))
    both = np.unique(key(*groups["test"][:2])[groups["test"][2] > np.log(0.95)])
    unl = key(*groups["unlabeled"][:2])[groups["unlabeled"][2] > np.log(0.95)]
    out["unlabeled_in_test_sure"] = float(np.isin(unl, both).mean())

    cnt_te = np.bincount(arg_te, minlength=NUM_POKEMON)
    unl_img = lab < 0
    cnt_un = np.bincount(arg_tr[unl_img], minlength=NUM_POKEMON)
    out.update(test_class_count_min=int(cnt_te.min()), test_class_count_max=int(cnt_te.max()),
               test_class_count_expected=len(arg_te) / NUM_POKEMON,
               unl_class_count_min=int(cnt_un.min()), unl_class_count_max=int(cnt_un.max()),
               unl_class_count_expected=float(unl_img.sum() / NUM_POKEMON))
    return out
