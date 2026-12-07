import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import os
import hashlib
import random
from collections import Counter, defaultdict

# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

INPUT_PATH = "train.csv"
OUTPUT_PATH = "parsed_data"
COLS = ["noisy_image1", "pokemon_id1", "noisy_image2", "pokemon_id2", "result"]
SCORE_BINS = [0, 2, 4, 6, 8, 10.0001]
FOLDS = 8
SEED = 42
VAL_FOLD = 0

def parse_id(value):
    s = str(value).strip()
    if s == "":
        return -1
    return int(s)

def load_csv(path, has_header = True):
    df = pd.read_csv(path, dtype = str, keep_default_na = False, header = 0 if has_header else None)
    
    # Checks 5 columns in CSV: HOPEFULLY data set is good enough to skip this portion
    if df.shape[1] != 5:
        raise ValueError(f"Expected 5 columns, found {df.shape[1]}: {list(df.columns)}")
        
    df.columns = COLS
    for c in [COLS[0], COLS[2]]:
        df[c] = df[c].str.strip()
    df[COLS[1]] = df[COLS[1]].map(parse_id)
    df[COLS[3]] = df[COLS[3]].map(parse_id)
    df[COLS[4]] = pd.to_numeric(df[COLS[4]].str.strip(), errors = "coerce")

    # Result range checker: HOPEFULLY data set is good enough to skip this portion
    bad = df[COLS[4]].isna() | (df[COLS[4]] < 0) | (df[COLS[4]] > 10)
    if bad.any():
        print(f"WARNING: Dropping {bad.sum()} rows with missing/out-of-range result")
        df = df[~bad].reset_index(drop = True)
        
    # Index checker: HOPEFULLY data set is good enough to skip this portion
    for c in [COLS[1], COLS[3]]:
        out = (df[c] >= 0) & ((df[c] < 1) | (df[c] > 1025))
        if out.any():
            print(f"WARNING: {out.sum()} values in {c} outside valid Pokemon range")
            
    return df

def propagate_ids(df):
    """
    This function seems unnecessary since basically:
    It scans all pairs of images to ids and sees if any matching image links between unfilled ids and not
    An image should correspond to 1 id so it's filling in the blanks.

    But I don't think this will ever get any matches because the data set is designed so that it won't
    """
    link_ids = defaultdict(set)
    for img_col, id_col in [(COLS[0], COLS[1]), (COLS[2], COLS[3])]:
        for link, pid in zip(df[img_col], df[id_col]):
            if pid >= 0:
                link_ids[link].add(pid)

    # Img link matches up to ID: HOPEFULLY data set is good enough to skip this portion
    conflicts = {k for k, v in link_ids.items() if len(v) > 1}
    if conflicts:
        print(f"WARNING: {len(conflicts)} image links have conflicting ids; not propagating those")
        
    link_to_id = {k: next(iter(v)) for k, v in link_ids.items() if len(v) == 1}
    filled = 0
    for img_col, id_col in [(COLS[0], COLS[1]), (COLS[2], COLS[3])]:
        new_ids = []
        for link, pid in zip(df[img_col], df[id_col]):
            if pid < 0 and link in link_to_id:
                pid = link_to_id[link]
                filled += 1
            new_ids.append(pid)
        df[id_col] = new_ids
    print(f"Propagated identity to {filled} previously unlabeled image slots")
    return df

def file_hash(path, cache):
    """
    Also unncessary function but it's one and run done so it doesn't matter that much:
    
    Checks if the SAME image is stored under different paths so that there's less to do
    """
    if path not in cache:
        try:
            with open(path, "rb") as f:
                cache[path] = hashlib.md5(f.read()).hexdigest()
        except OSError:
            cache[path] = path
    return cache[path]

def entity_key(link, pid, hash_images, cache):
    """
    Continuation of uselessness
    """
    if pid >= 0:
        return f"id:{pid}"
    return f"img:{file_hash(link, cache) if hash_images else link}"

def assign_folds(df, n_folds, seed):
    rng = random.Random(seed)

    group_rows = defaultdict(list)
    for i, key in enumerate(df["pair_key"]):
        group_rows[key].append(i)

    n_labeled = (df[COLS[1]] >= 0).astype(int) + (df[COLS[3]] >= 0).astype(int)
    strata = defaultdict(list)
    for key, rows in group_rows.items():
        mean_score = df[COLS[4]].iloc[rows].mean()
        score_bin = int(np.digitize(mean_score, SCORE_BINS) - 1)
        lab = int(round(n_labeled.iloc[rows].mean()))
        strata[(score_bin, lab)].append(key)

    fold_of_row = np.full(len(df), -1, dtype = int)
    global_size = [0] * n_folds
    for stratum in sorted(strata):
        keys = strata[stratum]
        rng.shuffle(keys)
        keys.sort(key = lambda k: -len(group_rows[k]))
        local_size = [0] * n_folds
        for k in keys:
            f = min(range(n_folds), key = lambda j: (local_size[j], global_size[j], rng.random()))
            for r in group_rows[k]:
                fold_of_row[r] = f
            local_size[f] += len(group_rows[k])
            global_size[f] += len(group_rows[k])
    return fold_of_row

def report(train, val):
    def stats(d, name):
        lab_rows = ((d[COLS[1]] >= 0) & (d[COLS[3]] >= 0)).mean()
        any_lab = ((d[COLS[1]] >= 0) | (d[COLS[3]] >= 0)).mean()
        print(f"{name:>5}: {len(d):6d} rows | both labeled {lab_rows:6.1%} | "
              f"any labeled {any_lab:6.1%} | score mean {d[COLS[4]].mean():.3f} "
              f"std {d[COLS[4]].std():.3f}")
    print()
    stats(train, "train")
    stats(val, "val")

    leaks = set(train["pair_key"]) & set(val["pair_key"])
    print(f"Pair groups in both splits (must be 0): {len(leaks)}")

    def ids(d):
        return set(d[COLS[1]][d[COLS[1]] >= 0]) | set(d[COLS[3]][d[COLS[3]] >= 0])

    tr_ids, va_ids = ids(train), ids(val)
    unseen = va_ids - tr_ids
    print(f"Distinct labeled Pokemon: train {len(tr_ids)}, val {len(va_ids)}, "
          f"val-only (never in train) {len(unseen)}")
    if unseen:
        print(f"  val-only ids: {sorted(unseen)[:20]}{' ...' if len(unseen) > 20 else ''}")

    counts = Counter(train[COLS[1]][train[COLS[1]] >= 0]) + Counter(train[COLS[3]][train[COLS[3]] >= 0])
    if counts:
        print(f"Train appearances per labeled Pokemon: min {min(counts.values())}, "
              f"median {int(np.median(list(counts.values())))}, max {max(counts.values())}")

def main():
    df = load_csv(INPUT_PATH)
    print(f"Loaded {len(df)} rows")
    df = propagate_ids(df)

    cache = {}
    k1 = [entity_key(l, p, True, cache) for l, p in zip(df[COLS[0]], df[COLS[1]])]
    k2 = [entity_key(l, p, True, cache) for l, p in zip(df[COLS[2]], df[COLS[3]])]
    df["pair_key"] = ["|".join(sorted(pair)) for pair in zip(k1, k2)]
    print(f"{df['pair_key'].nunique()} unordered pair groups")

    df["fold"] = assign_folds(df, FOLDS, SEED)
    df["label_1"] = np.where(df[COLS[1]] >= 0, df[COLS[1]] - 1, -1)
    df["label_2"] = np.where(df[COLS[3]] >= 0, df[COLS[3]] - 1, -1)

    train = df[df["fold"] != VAL_FOLD]
    val = df[df["fold"] == VAL_FOLD]
    report(train, val)

    os.makedirs(OUTPUT_PATH, exist_ok = True)

    out_cols = [COLS[0], COLS[1], "label_1", COLS[2], COLS[3], "label_2", COLS[4], "pair_key", "fold"]
    df[out_cols].to_csv(os.path.join(OUTPUT_PATH, "all_with_folds.csv"), index = False)
    train[out_cols].to_csv(os.path.join(OUTPUT_PATH, "train.csv"), index = False)
    val[out_cols].to_csv(os.path.join(OUTPUT_PATH, "val.csv"), index = False)

    print(f"\nWrote train.csv, val.csv, all_with_folds.csv to {OUTPUT_PATH}/")

if __name__ == "__main__":
    main()