"""
Predict battle-advantage scores for the test set and write the submission CSV.

    python predict.py --ckpt best_so_far.pt
    python predict.py --ckpt runs/exp1/final.pt --test-csv path/to/test.csv --root /path/to/project

Needs pokemon_matchup_model.py in the same folder. Works with any checkpoint
saved by train.py (stage2.pt, stage3.pt, final.pt), your best_so_far.pt, or
the injected_ckpt.pt (each holds "model", "mean" and "std").
"""

import os
import numpy as np
import pandas as pd
import torch
from PIL import Image
from pytorch_model import MatchupModel

# ================================================================ EDIT THESE
TEST_CSV = "test.csv"
IMG1_COL = "noisy_image1" 
IMG2_COL = "noisy_image2"
ID_COL = None               
ROOT = ""                    
OUT_CSV = "submission.csv"
MATCHUP_TERM = True   
BS = 512      
MODEL = "trained_model/stage2.pt"

def resolve_path(link, root):
    """Same job as resolve_path in train.py: turn a CSV link into a real file path."""
    link = link.strip()
    if os.path.isabs(link) or not root:
        return link
    return os.path.join(root, link)
# ====================================================================

def load_one(path):
    """Greyscale 32x32 uint8; transparent pixels go onto white (same as train.py)."""
    with Image.open(path) as im:
        if im.mode in ("RGBA", "LA") or "transparency" in im.info:
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        im = im.convert("L")
        if im.size != (32, 32):
            im = im.resize((32, 32), Image.BICUBIC)
        return np.asarray(im, dtype=np.uint8)

def load_images(links, root):
    arr = np.zeros((len(links), 32, 32), np.uint8)
    missing = []
    for i, link in enumerate(links):
        path = resolve_path(link, root)
        try:
            arr[i] = load_one(path)
        except (OSError, ValueError):
            missing.append(path)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} test images could not be read, e.g. {missing[:5]}. "
            f"Fix resolve_path() or pass --root.")
    return torch.from_numpy(arr).unsqueeze(1)  # (N,1,32,32) uint8

def write_csv(path, row_ids, scores):
    out = pd.DataFrame({"row_id": list(row_ids), "result": np.asarray(scores, dtype=np.float64)})
    out.to_csv(path, index=False, float_format="%.6f")
    return out

def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(TEST_CSV, dtype=str, keep_default_na=False)
    n = len(df)
    for col in (IMG1_COL, IMG2_COL):
        if col not in df.columns:
            raise KeyError(f"column '{col}' not in test CSV; columns are {list(df.columns)}")
    row_ids = df[ID_COL].tolist() if ID_COL else [f"test-{i:06d}" for i in range(n)]
    print(f"{n} test rows | device {dev}")

    links = sorted(set(df[IMG1_COL]) | set(df[IMG2_COL]))
    link2idx = {l: i for i, l in enumerate(links)}
    print(f"loading {len(links)} unique images ...")
    imgs = load_images(links, ROOT)
    idx1 = torch.as_tensor(df[IMG1_COL].map(link2idx).values, dtype=torch.long)
    idx2 = torch.as_tensor(df[IMG2_COL].map(link2idx).values, dtype=torch.long)

    ck = torch.load(MODEL, map_location=dev)
    mean, std = float(ck["mean"]), float(ck["std"])
    model = MatchupModel(matchup_term=MATCHUP_TERM).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()

    def prep(u8):
        return ((u8.to(dev).float() / 255.0) - mean) / std

    scores = []
    with torch.no_grad():
        for k in range(0, n, BS):
            xa = prep(imgs[idx1[k:k + BS]])
            xb = prep(imgs[idx2[k:k + BS]])
            logit, _, _ = model(xa, xb)
            scores.append((10 * torch.sigmoid(logit.double())).cpu())
            if (k // BS) % 20 == 0:
                print(f"  {min(k + BS, n)}/{n}")
    scores = torch.cat(scores).numpy()

    if np.isnan(scores).any():
        raise ValueError(f"{int(np.isnan(scores).sum())} NaN predictions; check the checkpoint")
    out = write_csv(OUT_CSV, row_ids, scores)
    print(f"wrote {OUT_CSV}: {len(out)} rows | score mean {scores.mean():.3f}, "
          f"min {scores.min():.4f}, max {scores.max():.4f}")
    print(out.head(5).to_string(index=False))
    if n != 80000:
        print(f"NOTE: expected 80000 rows, got {n}")

if __name__ == "__main__":
    main()