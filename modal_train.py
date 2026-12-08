import modal

"""
Run train.py on a Modal GPU.

One-time setup:
  pip install modal
  modal setup

Data layout expected on the "pokemon-data" volume:
  /data/images/train/..., /data/images/test/...   (CSV links look like "images/train/x.png")
  /data/parsed_data/train.csv, val.csv            (from split_data.py)

Upload once (paths on the left are local):
  modal volume put pokemon-data ./data/cs-3780-5780-fa-26-the-pokewar/data/data/images images
  modal volume put pokemon-data ./parsed_data parsed_data

Run:
  modal run modal_train.py
  # then download checkpoints:
  modal volume get pokemon-runs trained_model ./trained_model
"""

app = modal.App("pokemon-matchup")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "pandas", "pillow")
    .add_local_file("pytorch_model.py", "/app/pytorch_model.py")
    .add_local_file("train.py", "/app/train.py")
)

data_vol = modal.Volume.from_name("pokemon-data", create_if_missing=True)
runs_vol = modal.Volume.from_name("pokemon-runs", create_if_missing=True)


@app.function(
    image=image,
    gpu="A10G",
    timeout=6 * 60 * 60,
    volumes={"/data": data_vol, "/runs": runs_vol},
)
def train_remote(
    epochs1: int = 25,
    epochs2: int = 80,
    epochs3: int = 20,
    run_name: str = "exp1",
):
    import os
    import sys

    sys.path.insert(0, "/app")
    os.chdir("/app")
    import train as t

    t.IMG_PATH = "/data"
    t.TRAIN_PATH = "/data/parsed_data/train.csv"
    t.VAL_PATH = "/data/parsed_data/val.csv"
    t.OUTPUT_PATH_MODEL = f"/runs/{run_name}"
    t.EPOCHS1, t.EPOCHS2, t.EPOCHS3 = epochs1, epochs2, epochs3
    t.NO_AMP = False  # enable AMP on the datacenter GPU
    t.main()
    runs_vol.commit()


@app.local_entrypoint()
def main(
    epochs1: int = 25,
    epochs2: int = 80,
    epochs3: int = 20,
    run_name: str = "exp1",
):
    train_remote.remote(
        epochs1=epochs1, epochs2=epochs2, epochs3=epochs3, run_name=run_name
    )
