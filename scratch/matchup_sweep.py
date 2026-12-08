"""Sweep matchup-model configs on TRUE ids (labeled rows), 20% of rows held out.
usage: matchup_sweep.py '<name>={json}' ...   (appends one line per config to scratch/matchup_sweep.log)"""
import json, sys, time
import numpy as np
from pokewar import data, matchup

d = data.load("artifacts/pokewar.npz")
lab = d["train_label"]
labeled = lab[d["train_a"]] >= 0
a, b, y = lab[d["train_a"]][labeled], lab[d["train_b"]][labeled], d["train_y"][labeled]
rng = np.random.default_rng(0)
perm = rng.permutation(len(y))
nv = len(y) // 5
vi, ti = perm[:nv], perm[nv:]

for spec in sys.argv[1:]:
    name, js = spec.split("=", 1)
    cfg = json.loads(js)
    n_ens = cfg.pop("ens", 1)
    t0 = time.time()
    preds = []
    for s in range(n_ens):
        model, _ = matchup.fit(a[ti], b[ti], y[ti], {**cfg, "seed": s})
        preds.append(matchup.predict(model, a[vi], b[vi]))
    single = matchup.metrics(preds[0], y[vi])
    ens = matchup.metrics(np.mean(preds, 0), y[vi])
    tr = matchup.evaluate(model, a[ti[:nv]], b[ti[:nv]], y[ti[:nv]])
    line = (f"{name:28s} val rmse {single['rmse']:.4f} mae {single['mae']:.4f} | ens{n_ens} rmse {ens['rmse']:.4f} "
            f"mae {ens['mae']:.4f} | train rmse {tr['rmse']:.4f} | {time.time() - t0:.0f}s | {json.dumps(cfg)}")
    print(line, flush=True)
    with open("scratch/matchup_sweep.log", "a") as f:
        f.write(line + "\n")
