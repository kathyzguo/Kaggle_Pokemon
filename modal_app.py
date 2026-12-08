"""Modal app for the Pokewar pipeline.

One-time setup:
  uv venv .venv && uv pip install --python .venv/bin/python modal numpy pandas pillow torch
  .venv/bin/modal setup
  .venv/bin/python prep_data.py
  .venv/bin/modal volume create pokewar
  .venv/bin/modal volume put pokewar artifacts/pokewar.npz data/pokewar.npz

Deploy (re-run after every code change), then launch jobs with launch.py:
  .venv/bin/modal deploy modal_app.py
  .venv/bin/python launch.py spawn train_classifier '{"name": "r18", "arch": "resnet18"}'
  .venv/bin/python launch.py status
"""
import modal

app = modal.App("pokewar")
vol = modal.Volume.from_name("pokewar")
DATA = "/vol/data/pokewar.npz"
RUNS = "/vol/runs"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.15.0", "numpy==2.3.5")
    .add_local_python_source("pokewar")
)


@app.function(image=image, gpu="A10G", timeout=8 * 3600, volumes={"/vol": vol})
def train_classifier(cfg: dict):
    from pokewar import classifier

    result = classifier.train(cfg, DATA, f"{RUNS}/{cfg['name']}")
    vol.commit()
    return result


@app.function(image=image, gpu="T4", timeout=4 * 3600, volumes={"/vol": vol})
def matchup_holdout(cfg: dict):
    """cfg: matchup config plus optional "name" and "ens" (ensemble size)."""
    import time

    from pokewar import data, matchup

    cfg = dict(cfg)
    name, n_ens = cfg.pop("name", None), cfg.pop("ens", 1)
    t0 = time.time()
    result = matchup.holdout_eval(data.load(DATA), cfg, n_ens)
    return dict(name=name, **result, minutes=(time.time() - t0) / 60)


@app.function(image=image, memory=24 * 1024, timeout=3600, volumes={"/vol": vol})
def analyze_structure(cfg: dict):
    from pokewar import analysis

    vol.reload()
    return analysis.structure(cfg, DATA, RUNS)


@app.function(image=image, gpu="A10G", memory=32 * 1024, timeout=4 * 3600, volumes={"/vol": vol})
def e2e(cfg: dict):
    from pokewar import pipeline

    vol.reload()
    result = pipeline.run(cfg, DATA, RUNS, f"{RUNS}/{cfg['name']}")
    vol.commit()
    return result


@app.function(image=image, gpu="A10G", memory=32 * 1024, timeout=4 * 3600, volumes={"/vol": vol})
def make_pseudo(cfg: dict):
    from pokewar import pseudo

    vol.reload()
    result = pseudo.make(cfg, DATA, RUNS, f"{RUNS}/{cfg['name']}.npz")
    vol.commit()
    return result


@app.function(image=image, gpu="H100", memory=32 * 1024, timeout=3600, volumes={"/vol": vol})
def fast_pipeline(cfg: dict):
    """Whole pipeline from scratch under a small time budget: classifier -> pseudo-labels ->
    classifier retrain -> matchup + constrained decoding. Returns per-stage minutes."""
    import time

    from pokewar import classifier, pipeline, pseudo

    name, t0, times = cfg["name"], time.time(), {}
    cls = dict(arch="resnet18", affine_p=0.0, bs=1024, lr=0.4, warmup_epochs=1, epochs=cfg.get("epochs1", 12))
    mcfg = dict(dim=128, hidden=1024, dropout=0.2, layers=4, lr=5e-3, emb_dropout=0.1,
                bs=8192, epochs=cfg.get("m_epochs", 400))

    classifier.train({**cls, "name": f"{name}_c1"}, DATA, f"{RUNS}/{name}_c1")
    times["classifier1"] = time.time() - t0
    pseudo.make(dict(name=f"{name}_ps", classifiers=[f"{name}_c1"], matchup=mcfg, matchup_ens=1),
                DATA, RUNS, f"{RUNS}/{name}_ps.npz")
    times["pseudo"] = time.time() - t0 - times["classifier1"]
    classifier.train({**cls, "name": f"{name}_c2", "epochs": cfg.get("epochs2", 12),
                      "pseudo": f"{RUNS}/{name}_ps.npz"}, DATA, f"{RUNS}/{name}_c2")
    times["classifier2"] = time.time() - t0 - times["classifier1"] - times["pseudo"]
    result = pipeline.run(dict(name=name, classifiers=[f"{name}_c2"], matchup=mcfg, matchup_ens=1,
                               pseudo=f"{RUNS}/{name}_ps.npz", submit=True), DATA, RUNS, f"{RUNS}/{name}")
    times["final"] = time.time() - t0 - sum(times.values())
    vol.commit()
    return dict(result, total_minutes=(time.time() - t0) / 60, **{f"{k}_min": v / 60 for k, v in times.items()})
