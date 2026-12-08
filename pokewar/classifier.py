"""Train an image -> pokemon id classifier and export logits for every train and test image.

Outputs in out_dir:
  cfg.json, history.json, model.pt
  logits_train.npy  float16 [n_train_imgs, 1025]   (TTA-averaged)
  logits_test.npy   float16 [n_test_imgs, 1025]
"""
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import NUM_POKEMON, nets
from .aug import Augment, mixup_cutmix
from .data import image_folds, load

DEFAULTS = dict(
    arch="resnet18", dropout=0.0, head_dropout=0.0, upsample=1,
    val_fold=0,            # -1: train on every labeled image (no validation)
    epochs=40, bs=512, lr=0.2, wd=5e-4, warmup_epochs=2, label_smoothing=0.1,
    aug_strength=1.0, affine_p=0.7, mixup=0.0, cutmix=0.0,
    ema_decay=0.999,
    pseudo=None,           # npz with train_idx/train_lab/test_idx/test_lab (hard pseudo-labels)
    pseudo_weight=1.0,
    compile=False, seed=0,
)


class EMA:
    def __init__(self, model, decay):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay, self.step = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.step += 1
        d = min(self.decay, (1 + self.step) / (10 + self.step))
        for s, p in zip(self.model.parameters(), model.parameters()):
            s.lerp_(p.detach(), 1 - d)
        for s, b in zip(self.model.buffers(), model.buffers()):
            s.copy_(b)


@torch.no_grad()
def predict_logits(model, imgs, aug, bs=4096, tta=True):
    """Logits for uint8 images [N,1,32,32] on the model's device, averaged over hflip."""
    model.eval()
    out = []
    for k in range(0, len(imgs), bs):
        x = aug(imgs[k:k + bs], False).contiguous(memory_format=torch.channels_last)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.device.type == "cuda"):
            lg = model(x).float()
            if tta:
                lg = (lg + model(x.flip(-1)).float()) / 2
        out.append(lg)
    return torch.cat(out)


def train(cfg, data_path, out_dir):
    cfg = {**DEFAULTS, **cfg}
    unknown = set(cfg) - set(DEFAULTS) - {"name"}
    if unknown:
        raise ValueError(f"unknown config keys: {unknown}")
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    os.makedirs(out_dir, exist_ok=True)

    d = load(data_path)
    n_train = len(d["train_imgs"])
    imgs = torch.from_numpy(np.concatenate([d["train_imgs"], d["test_imgs"]])).unsqueeze(1).to(dev)
    label = torch.from_numpy(d["train_label"].astype(np.int64))
    folds = torch.from_numpy(image_folds(d["train_label"]).astype(np.int64))

    is_val = folds == cfg["val_fold"] if cfg["val_fold"] >= 0 else torch.zeros_like(folds, dtype=torch.bool)
    tr_idx = torch.nonzero((label >= 0) & ~is_val).flatten()
    tr_lab = label[tr_idx]
    tr_w = torch.ones(len(tr_idx))
    va_idx = torch.nonzero(is_val).flatten().to(dev)
    va_lab = label[is_val].to(dev)
    if cfg["pseudo"]:
        with np.load(cfg["pseudo"]) as z:
            p_idx = torch.from_numpy(np.concatenate([z["train_idx"], z["test_idx"] + n_train]).astype(np.int64))
            p_lab = torch.from_numpy(np.concatenate([z["train_lab"], z["test_lab"]]).astype(np.int64))
        if (label[p_idx[p_idx < n_train]] >= 0).any():
            raise ValueError("pseudo-labels must only cover unlabeled images")
        tr_idx, tr_lab = torch.cat([tr_idx, p_idx]), torch.cat([tr_lab, p_lab])
        tr_w = torch.cat([tr_w, torch.full((len(p_idx),), cfg["pseudo_weight"])])
    tr_idx, tr_lab, tr_w = tr_idx.to(dev), tr_lab.to(dev), tr_w.to(dev)
    print(f"device {dev} | train imgs {len(tr_idx)} | val imgs {len(va_idx)} | cfg {cfg}", flush=True)

    x = imgs[tr_idx[:20000]].float() / 255
    aug = Augment(x.mean().item(), x.std().item(), cfg["aug_strength"], cfg["affine_p"])
    del x

    model = nets.build(cfg["arch"], dropout=cfg["dropout"], head_dropout=cfg["head_dropout"], upsample=cfg["upsample"])
    model = model.to(dev).to(memory_format=torch.channels_last)
    ema = EMA(model, cfg["ema_decay"])
    fwd = torch.compile(model) if cfg["compile"] else model
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.SGD([dict(params=decay, weight_decay=cfg["wd"]), dict(params=no_decay, weight_decay=0)],
                          lr=cfg["lr"], momentum=0.9, nesterov=True)
    bs, N = cfg["bs"], len(tr_idx)
    steps_per_epoch = N // bs
    total, warm = steps_per_epoch * cfg["epochs"], steps_per_epoch * cfg["warmup_epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    amp = dev.type == "cuda"
    ls = cfg["label_smoothing"]
    history, t_start = [], time.time()

    for ep in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(N, device=dev)
        tot, t0 = 0.0, time.time()
        for s in range(steps_per_epoch):
            idx = perm[s * bs:(s + 1) * bs]
            xb = aug(imgs[tr_idx[idx]], True)
            yb = F.one_hot(tr_lab[idx], NUM_POKEMON).float() * (1 - ls) + ls / NUM_POKEMON
            xb, yb = mixup_cutmix(xb, yb, cfg["mixup"], cfg["cutmix"])
            xb = xb.contiguous(memory_format=torch.channels_last)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                logits = fwd(xb)
            loss = (-(yb * F.log_softmax(logits.float(), -1)).sum(-1) * tr_w[idx]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step(); ema.update(model)
            tot += loss.item()
        rec = dict(epoch=ep + 1, loss=tot / steps_per_epoch, sec=time.time() - t0)
        if len(va_idx) and ((ep + 1) % 2 == 0 or ep >= cfg["epochs"] - 3):
            for tag, m in (("raw", model), ("ema", ema.model)):
                lg = predict_logits(m, imgs[va_idx], aug, tta=False)
                rec[f"{tag}_acc"] = (lg.argmax(-1) == va_lab).float().mean().item()
                rec[f"{tag}_nll"] = F.cross_entropy(lg, va_lab).item()
        history.append(rec)
        print("  " + " | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()), flush=True)

    final = ema.model
    result = dict(name=cfg.get("name"), minutes=(time.time() - t_start) / 60,
                  params_m=sum(p.numel() for p in model.parameters()) / 1e6)
    if len(va_idx):
        if history[-1]["raw_nll"] < history[-1]["ema_nll"]:
            final = model
        lg = predict_logits(final, imgs[va_idx], aug, tta=True)
        result.update(val_acc=(lg.argmax(-1) == va_lab).float().mean().item(),
                      val_top5=(lg.topk(5, -1).indices == va_lab[:, None]).any(-1).float().mean().item(),
                      val_nll=F.cross_entropy(lg, va_lab).item(),
                      val_acc_no_tta=max(history[-1]["raw_acc"], history[-1]["ema_acc"]))
    logits = predict_logits(final, imgs, aug, tta=True).cpu().numpy().astype(np.float16)
    np.save(os.path.join(out_dir, "logits_train.npy"), logits[:n_train])
    np.save(os.path.join(out_dir, "logits_test.npy"), logits[n_train:])
    torch.save(dict(model=final.state_dict(), cfg=cfg, mean=aug.mean, std=aug.std), os.path.join(out_dir, "model.pt"))
    with open(os.path.join(out_dir, "cfg.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(dict(result=result, history=history), f, indent=1)
    print("RESULT", json.dumps(result), flush=True)
    return result
