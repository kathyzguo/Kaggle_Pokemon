import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import os
import random
import torch
import torch.nn.functional as F
import copy
import json
import math
import time
from PIL import Image
from pytorch_model import MatchupModel, matchup_loss

"""
Three-stage training for the Pokemon matchup model (pokemon_matchup_model.py).

Inputs: train.csv / val.csv written by split_dataset.py
        (columns: img_1, id_1, label_1, img_2, id_2, label_2, result, pair_key, fold)

Stages
  1. Identity pretraining  - encoder + classifier on unique labeled images
  2. Joint training        - score BCE + lam * identity CE on all pairs (EMA weights evaluated)
  3. Pseudo-labels (opt.)  - same as 2, plus confident pseudo-labels for unlabeled sides;
                             kept only if it beats stage 2 on validation

Example
  python train.py --train-csv splits/train.csv --val-csv splits/val.csv \
      --root /path/to/images --out-dir runs/exp1

Baseline for the ablation "does the skew-symmetric term help?":
  python train.py ... --no-matchup --out-dir runs/strength_only
"""

COLS = ["noisy_image1", "pokemon_id1", "noisy_image2", "pokemon_id2", "result"]
IMG_PATH = ""
TRAIN_PATH = "parsed_data/train.csv"
VAL_PATH = "parsed_data/val.csv"
OUTPUT_PATH_MODEL = "trained_model"
EPOCHS1 = 25
EPOCHS2 = 1
EPOCHS3 = 0
BATCH_SIZE = 256
LR1 = 0.001
LR_ENC = 0.0003
LR_HEAD = 0.001
WD = 0.05
LAM = 1.0
EMA_DECAY = 0.999
PATIENCE = 10
PSEUDO_THRESHOLD = 0.97
NO_MATCHUP = True
DETACH_P = 0
INIT = "trained_model/stage1.pt"
MAX_ROWS = 0
NO_AMP = True
SEED = 0

# ------------------------------------------------------------------ images

def load_one(path):
    """Greyscale 32x32 uint8. Transparent pixels are composited onto white."""
    with Image.open(path) as im:
        if im.mode in ("RGBA", "LA") or "transparency" in im.info:
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        im = im.convert("L")
        resized = im.size != (32, 32)
        if resized:
            im = im.resize((32, 32), Image.BICUBIC)
        return np.asarray(im, dtype=np.uint8), resized

def load_images(links, root):
    arr = np.zeros((len(links), 32, 32), np.uint8)
    missing, n_resized = [], 0
    for i, link in enumerate(links):
        path = os.path.join(IMG_PATH, link)
        try:
            arr[i], r = load_one(path)
            n_resized += r
        except (OSError, ValueError):
            missing.append(path)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} images could not be read, e.g. {missing[:5]}. "
            f"Fix IMG_PATH in train.py or pass --root.")
    if n_resized:
        print(f"NOTE: resized {n_resized} images to 32x32")
    return torch.from_numpy(arr).unsqueeze(1)  # (N,1,32,32) uint8

class Augment:
    """GPU batch augmentation: shift, flip, brightness/contrast. No color (data is greyscale)."""
    def __init__(self, mean, std, pad=3):
        self.mean, self.std, self.pad = mean, std, pad

    def __call__(self, x_uint8, train):
        x = x_uint8.float() / 255.0
        if train:
            B, dev, p = x.shape[0], x.device, self.pad
            xp = F.pad(x, (p, p, p, p), mode="replicate")
            i = torch.randint(0, 2 * p + 1, (B,), device=dev)
            j = torch.randint(0, 2 * p + 1, (B,), device=dev)
            ar = torch.arange(32, device=dev)
            rows = (i[:, None] + ar)[:, :, None]
            cols = (j[:, None] + ar)[:, None, :]
            x = xp[torch.arange(B, device=dev)[:, None, None], 0, rows, cols].unsqueeze(1)
            flip = torch.rand(B, device=dev) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
            c = 0.8 + 0.4 * torch.rand(B, 1, 1, 1, device=dev)
            b = (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * 0.2
            x = ((x - 0.5) * c + 0.5 + b).clamp(0, 1)
        return (x - self.mean) / self.std

# ------------------------------------------------------------------ training utils
class EMA:
    def __init__(self, model, decay=0.999):
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.decay, self.step = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.step += 1
        d = min(self.decay, (1 + self.step) / (10 + self.step))
        for s, p in zip(self.model.parameters(), model.parameters()):
            s.mul_(d).add_(p.detach(), alpha=1 - d)
        for s, b in zip(self.model.buffers(), model.buffers()):
            s.copy_(b)

def make_optimizer(model, lr_enc, lr_head, wd):
    enc_ids = {id(p) for p in model.encoder.parameters()}
    groups = {}
    for p in model.parameters():
        is_enc = id(p) in enc_ids
        decay = p.ndim >= 2  # no weight decay on biases / BN
        groups.setdefault((is_enc, decay), []).append(p)
    return torch.optim.AdamW([
        dict(params=ps, lr=(lr_enc if is_enc else lr_head), weight_decay=(wd if decay else 0.0))
        for (is_enc, decay), ps in groups.items()
    ])

def make_scheduler(opt, total_steps, warmup_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)

def clone_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def eval_identity(model, imgs, ids, labels, aug, bs=1024):
    model.eval()
    out = []
    for k in range(0, len(ids), bs):
        out.append(model.classifier(model.encoder(aug(imgs[ids[k:k + bs]], False))).float())
    logits = torch.cat(out)
    return logits, (logits.argmax(-1) == labels).float().mean().item()

@torch.no_grad()
def evaluate(model, data, imgs, aug, bs=1024):
    model.eval()
    lg, ida, idb = [], [], []
    N = len(data["y"])
    for k in range(0, N, bs):
        sl = slice(k, k + bs)
        xa = aug(imgs[data["a"][sl]], False)
        xb = aug(imgs[data["b"][sl]], False)
        l, ia, ib = model(xa, xb)
        lg.append(l.float()); ida.append(ia.float()); idb.append(ib.float())
    logit = torch.cat(lg)
    y = data["y"]
    pred = 10 * torch.sigmoid(logit)
    decided = (y - 5).abs() > 1e-6
    out = dict(
        bce=F.binary_cross_entropy_with_logits(logit, y / 10).item(),
        mae=(pred - y).abs().mean().item(),
        rmse=((pred - y) ** 2).mean().sqrt().item(),
        win_acc=((pred > 5) == (y > 5))[decided].float().mean().item(),
    )
    id_logits = torch.cat([torch.cat(ida), torch.cat(idb)])
    id_labels = torch.cat([data["la"], data["lb"]])
    m = id_labels >= 0
    out["id_logits"], out["id_labels"] = id_logits[m], id_labels[m]
    out["id_acc"] = (out["id_logits"].argmax(-1) == out["id_labels"]).float().mean().item() if m.any() else float("nan")
    return out

def fmt(m):
    return (f"bce {m['bce']:.4f} | mae {m['mae']:.3f} | rmse {m['rmse']:.3f} | "
            f"win_acc {m['win_acc']:.3f} | id_acc {m['id_acc']:.3f}")

def fit_temperature(logits, labels):
    logits, labels = logits.cpu().float(), labels.cpu()
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)
    
    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss
    opt.step(closure)
    return float(log_t.exp().item())

def report_calibration(logits, labels, T, thr):
    logits, labels = logits.cpu(), labels.cpu()
    nll0 = F.cross_entropy(logits, labels).item()
    nll1 = F.cross_entropy(logits / T, labels).item()
    conf, pred = (logits / T).softmax(-1).max(-1)
    keep = conf > thr
    prec = (pred[keep] == labels[keep]).float().mean().item() if keep.any() else float("nan")
    print(f"  calibration: T={T:.3f} | NLL {nll0:.4f} -> {nll1:.4f} | "
          f"above conf>{thr}: coverage {keep.float().mean().item():.1%}, precision {prec:.1%}")
    return prec

# ------------------------------------------------------------------ stage 1
def run_stage1(model, imgs, tr1, va1, unseen_mask, aug, dev, use_amp):
    """tr1/va1: dict(ids=image indices, lab=labels) of unique labeled images."""
    print("\n=== Stage 1: identity pretraining ===")
    print("train labels:", tr1["lab"].min().item(), tr1["lab"].max().item(), len(tr1["lab"]))
    print("val labels:  ", va1["lab"].min().item(), va1["lab"].max().item(), len(va1["lab"]))
    N, bs = len(tr1["ids"]), BATCH_SIZE
    steps_per_epoch = max(1, N // bs)
    opt = make_optimizer(model, LR1, LR1, WD)
    sched = make_scheduler(opt, steps_per_epoch * EPOCHS1, steps_per_epoch)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    best_acc, best_state = -1.0, None

    for ep in range(EPOCHS1):
        model.train()
        perm = torch.randperm(N, device=dev)
        t0, tot = time.time(), 0.0
        for s in range(steps_per_epoch):
            idx = perm[s * bs:(s + 1) * bs]
            x = aug(imgs[tr1["ids"][idx]], True)
            y = tr1["lab"][idx]
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model.classifier(model.encoder(x))
            loss = F.cross_entropy(logits.float(), y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        _, acc = eval_identity(model, imgs, va1["ids"], va1["lab"], aug)
        msg = f"  ep {ep + 1:3d}/{EPOCHS1} loss {tot / steps_per_epoch:.3f} | val id_acc {acc:.3f}"
        if unseen_mask.any():
            _, acc_u = eval_identity(model, imgs, va1["ids"][unseen_mask], va1["lab"][unseen_mask], aug)
            msg += f" (image never seen in train: {acc_u:.3f}, n={int(unseen_mask.sum())})"
        print(msg + f" | {time.time() - t0:.0f}s")
        if acc > best_acc:
            best_acc, best_state = acc, clone_state(model)
    model.load_state_dict(best_state)
    print(f"  best val id_acc {best_acc:.3f}")
    if not unseen_mask.any():
        print("  NOTE: every validation image also appears in train, so identity accuracy is "
              "memorization-level. Trust the score metrics more.")
    return best_acc

# ------------------------------------------------------------------ stages 2 and 3
def run_joint(model, tr, va, imgs, aug, dev, use_amp, name, epochs, lr_scale,
              use_pseudo=False, temperature=1.0):
    print(f"\n=== {name} ===")
    N, bs = len(tr["y"]), BATCH_SIZE
    steps_per_epoch = max(1, N // bs)
    opt = make_optimizer(model, LR_ENC * lr_scale, LR_HEAD * lr_scale, WD)
    sched = make_scheduler(opt, steps_per_epoch * epochs, steps_per_epoch)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    ema = EMA(model, EMA_DECAY)
    best = dict(bce=float("inf"))
    best_state, bad, history = None, 0, []

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N, device=dev)
        t0, tot_s, tot_i = time.time(), 0.0, 0.0
        for s in range(steps_per_epoch):
            idx = perm[s * bs:(s + 1) * bs]
            xa = aug(imgs[tr["a"][idx]], True)
            xb = aug(imgs[tr["b"][idx]], True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss, ls, li = matchup_loss(
                    model, xa, xb, tr["y"][idx], tr["la"][idx], tr["lb"][idx],
                    lam=LAM, pseudo_threshold=PSEUDO_THRESHOLD,
                    use_pseudo=use_pseudo, temperature=temperature)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            ema.update(model)
            tot_s += ls.item(); tot_i += li.item()
        m = evaluate(ema.model, va, imgs, aug)
        history.append({k: v for k, v in m.items() if not k.startswith("id_l")} |
                       dict(epoch=ep + 1, train_score_bce=tot_s / steps_per_epoch,
                            train_id_ce=tot_i / steps_per_epoch))
        flag = ""
        if m["bce"] < best["bce"] - 1e-5:
            best, best_state, bad, flag = m, clone_state(ema.model), 0, "  *best*"
        else:
            bad += 1
        print(f"  ep {ep + 1:3d}/{epochs} train bce {tot_s / steps_per_epoch:.4f} id_ce "
              f"{tot_i / steps_per_epoch:.3f} | val {fmt(m)} | {time.time() - t0:.0f}s{flag}")
        if bad >= PATIENCE:
            print(f"  early stop (no val improvement for {PATIENCE} epochs)")
            break
    return best, best_state, history

# ------------------------------------------------------------------ main
def to_dev(df, link2idx, dev):
    t = lambda v, dt: torch.as_tensor(np.asarray(v), dtype=dt, device=dev)
    return dict(a=t(df[COLS[0]].map(link2idx).values, torch.long),
                b=t(df[COLS[2]].map(link2idx).values, torch.long),
                la=t(df["label_1"].values, torch.long), lb=t(df["label_2"].values, torch.long),
                y=t(df[COLS[4]].values, torch.float32))

def unique_labeled(df, link2idx, dev):
    both = pd.concat([df[[COLS[0], "label_1"]].set_axis(["img", "lab"], axis=1),
                      df[[COLS[2], "label_2"]].set_axis(["img", "lab"], axis=1)])
    both = both[both["lab"] >= 0].drop_duplicates()
    dup = both["img"].duplicated(keep="first")
    if dup.any():
        print(f"WARNING: {int(dup.sum())} image links have conflicting labels; keeping the first")
        both = both[~dup]
    ids = torch.as_tensor(both["img"].map(link2idx).values, dtype=torch.long, device=dev)
    lab = torch.as_tensor(both["lab"].values, dtype=torch.long, device=dev)
    return dict(ids=ids, lab=lab), set(both["img"])

def main(): 
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda" and not NO_AMP
    torch.backends.cudnn.benchmark = True
    os.makedirs(OUTPUT_PATH_MODEL, exist_ok=True)
    print(f"device {dev} | amp {use_amp}")

    tr_df = pd.read_csv(TRAIN_PATH, dtype={COLS[0]: str, COLS[2]: str})
    va_df = pd.read_csv(VAL_PATH, dtype={COLS[0]: str, COLS[2]: str})
    if MAX_ROWS:
        tr_df = tr_df.sample(min(MAX_ROWS, len(tr_df)), random_state=SEED)
        va_df = va_df.sample(min(MAX_ROWS // 7 + 1, len(va_df)), random_state=SEED)
    print(f"train rows {len(tr_df)} | val rows {len(va_df)}")

    links = sorted(set(tr_df.noisy_image1) | set(tr_df.noisy_image2) | set(va_df.noisy_image1) | set(va_df.noisy_image2))
    link2idx = {l: i for i, l in enumerate(links)}
    print(f"loading {len(links)} unique images ...")
    imgs = load_images(links, IMG_PATH).to(dev)

    train_idx = torch.as_tensor(
        sorted({link2idx[l] for l in set(tr_df.noisy_image1) | set(tr_df.noisy_image2)}), device=dev)
    x = imgs[train_idx].float() / 255.0
    aug = Augment(x.mean().item(), x.std().item())
    del x

    tr, va = to_dev(tr_df, link2idx, dev), to_dev(va_df, link2idx, dev)
    tr1, tr_links = unique_labeled(tr_df, link2idx, dev)
    va1, va_links = unique_labeled(va_df, link2idx, dev)
    unseen = torch.as_tensor([l not in tr_links for l in
                              [links[i] for i in va1["ids"].tolist()]], device=dev)

    # baselines, for context
    y = va["y"]
    t = (y / 10).clamp(1e-6, 1 - 1e-6)
    floor = -(t * t.log() + (1 - t) * (1 - t).log()).mean().item()
    print(f"\nBaselines on val: predict-5 MAE {(y - 5).abs().mean().item():.3f} | "
          f"BCE at p=0.5 {math.log(2):.4f} | BCE floor if score were perfectly predictable {floor:.4f}")

    model = MatchupModel(matchup_term=not NO_MATCHUP, detach_p=DETACH_P).to(dev)
    results = {}

    # ---- stage 1
    if INIT:
        ck = torch.load(INIT, map_location=dev)
        model.load_state_dict(ck["model"])
        print(f"loaded {INIT}; skipping stage 1")
    elif EPOCHS1 > 0:
        run_stage1(model, imgs, tr1, va1, unseen, aug, dev, use_amp)
        torch.save(dict(model=model.state_dict(), mean=aug.mean, std=aug.std,
                        ), os.path.join(OUTPUT_PATH_MODEL, "stage1.pt"))

    # ---- stage 2
    best2, state2, hist2 = run_joint(model, tr, va, imgs, aug, dev, use_amp,
                                     "Stage 2: joint training", EPOCHS2, 1.0)
    model.load_state_dict(state2)
    torch.save(dict(model=state2, mean=aug.mean, std=aug.std, val=_scalars(best2),),
               os.path.join(OUTPUT_PATH_MODEL, "stage2.pt"))
    print(f"\nStage 2 best: {fmt(best2)}")
    final_name, final_state, final_val = "stage2", state2, best2
    hist3 = []

    # ---- stage 3
    if EPOCHS3 > 0:
        print("\nCalibrating identity classifier on validation ...")
        m = evaluate(model, va, imgs, aug)
        T = fit_temperature(m["id_logits"], m["id_labels"])
        prec = report_calibration(m["id_logits"], m["id_labels"], T, PSEUDO_THRESHOLD)
        if not (prec >= PSEUDO_THRESHOLD - 0.01):
            print(f"  WARNING: precision at the threshold is below {PSEUDO_THRESHOLD}; "
                  f"pseudo-labels will be noisy. Consider --pseudo-threshold 0.99 or skipping stage 3.")
        best3, state3, hist3 = run_joint(model, tr, va, imgs, aug, dev, use_amp,
                                         "Stage 3: pseudo-labels", EPOCHS3, 0.3,
                                         use_pseudo=True, temperature=T)
        if state3 is not None:
            torch.save(dict(model=state3, mean=aug.mean, std=aug.std, val=_scalars(best3),
                            ), os.path.join(OUTPUT_PATH_MODEL, "stage3.pt"))
            print(f"\nStage 3 best: {fmt(best3)}")
            if best3["bce"] < best2["bce"]:
                final_name, final_state, final_val = "stage3", state3, best3

    torch.save(dict(model=final_state, mean=aug.mean, std=aug.std, val=_scalars(final_val),
                    ), os.path.join(OUTPUT_PATH_MODEL, "final.pt"))
    with open(os.path.join(OUTPUT_PATH_MODEL, "history.json"), "w") as f:
        json.dump(dict(stage2=hist2, stage3=hist3), f, indent=1)
    print(f"\nFinal model = {final_name}: {fmt(final_val)}")
    print(f"Saved {os.path.join(OUTPUT_PATH_MODEL, 'final.pt')}")

def _scalars(m):
    return {k: v for k, v in m.items() if isinstance(v, float)}

if __name__ == "__main__":
    main()