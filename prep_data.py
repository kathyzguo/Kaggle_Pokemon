"""Pack the raw Kaggle data (390k tiny PNGs + CSVs) into one compressed array file.

Usage:
  .venv/bin/python prep_data.py

Output: artifacts/pokewar.npz
  train_imgs   uint8  [229600, 32, 32]  unique train images
  train_label  int16  [229600]          0..1024, or -1 when the image is never labeled
  train_a/b    int32  [264000]          row -> index into train_imgs
  train_y      float32[264000]          result in [0, 10]
  test_imgs    uint8  [160000, 32, 32]  unique test images
  test_a/b     int32  [80000]           row -> index into test_imgs (row order = test.csv order)
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

RAW = "data/cs-3780-5780-fa-26-the-pokewar/data/data"
OUT = "artifacts/pokewar.npz"
NUM_POKEMON = 1025


def load_image(link):
    # CSV links look like "images/train/x.png"; on disk it is RAW/train/x.png
    with Image.open(os.path.join(RAW, link.removeprefix("images/"))) as im:
        if im.mode != "L" or im.size != (32, 32):
            raise ValueError(f"unexpected image format {im.mode} {im.size}: {link}")
        return np.asarray(im, dtype=np.uint8)


def load_images(links):
    with ThreadPoolExecutor(16) as pool:
        return np.stack(list(pool.map(load_image, links, chunksize=512)))


def main():
    tr = pd.read_csv(os.path.join(RAW, "train.csv"))
    te = pd.read_csv(os.path.join(RAW, "test.csv"))
    img1, id1, img2, id2, res = tr.columns

    slots = pd.concat([tr[[img1, id1]].set_axis(["img", "id"], axis=1),
                       tr[[img2, id2]].set_axis(["img", "id"], axis=1)])
    train_links = np.sort(slots["img"].unique())
    labeled = slots.dropna().drop_duplicates()
    if labeled["img"].duplicated().any():
        raise ValueError("an image has conflicting pokemon ids")
    link_to_label = dict(zip(labeled["img"], labeled["id"].astype(int) - 1))
    train_label = np.array([link_to_label.get(l, -1) for l in train_links], dtype=np.int16)
    if train_label.max() != NUM_POKEMON - 1 or train_label[train_label >= 0].min() != 0:
        raise ValueError("pokemon ids are not 1..1025")

    test_links = np.sort(pd.concat([te[img1], te[img2]]).unique())
    tr_idx = {l: i for i, l in enumerate(train_links)}
    te_idx = {l: i for i, l in enumerate(test_links)}

    print(f"loading {len(train_links)} train + {len(test_links)} test images ...")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(
        OUT,
        train_imgs=load_images(train_links),
        train_label=train_label,
        train_a=tr[img1].map(tr_idx).to_numpy(np.int32),
        train_b=tr[img2].map(tr_idx).to_numpy(np.int32),
        train_y=tr[res].to_numpy(np.float32),
        test_imgs=load_images(test_links),
        test_a=te[img1].map(te_idx).to_numpy(np.int32),
        test_b=te[img2].map(te_idx).to_numpy(np.int32),
    )
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
