"""Dataset loading and the fixed validation protocol.

Validation protocol (mirrors the test set, where every image and every pair is unseen):
  - labeled train images are split into N_FOLDS image folds, stratified per pokemon
  - a classifier validated on fold k never sees fold-k images
  - the end-to-end validation rows of fold k are the labeled rows whose two images are
    both in fold k; the matchup model never trains on those rows
"""
import numpy as np

N_FOLDS = 5
FOLD_SEED = 0


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def image_folds(train_label):
    """Fold id per train image, stratified per pokemon. -1 for unlabeled images."""
    rng = np.random.default_rng(FOLD_SEED)
    folds = np.full(len(train_label), -1, dtype=np.int8)
    order = rng.permutation(len(train_label))
    order = order[train_label[order] >= 0]
    order = order[np.argsort(train_label[order], kind="stable")]  # grouped by class, random within
    labels = train_label[order]
    starts = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]])
    pos_in_class = np.arange(len(order)) - np.repeat(starts, np.diff(np.r_[starts, len(order)]))
    folds[order] = pos_in_class % N_FOLDS
    return folds


def row_split(d, val_fold):
    """Boolean masks over train rows: (labeled, end-to-end validation rows of val_fold)."""
    lab = d["train_label"]
    labeled = lab[d["train_a"]] >= 0
    if val_fold < 0:
        return labeled, np.zeros(len(labeled), bool)
    folds = image_folds(lab)
    val = (folds[d["train_a"]] == val_fold) & (folds[d["train_b"]] == val_fold)
    return labeled, val
