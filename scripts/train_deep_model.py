"""
CareBot AI - Deep learning disease model (DDXPlus)

A residual MLP trained with PyTorch on the full DDXPlus dataset, designed
around how CareBot is actually used (a handful of symptoms, often no age/sex):

  * Dynamic partial-symptom augmentation: every epoch each patient is shown
    with a *new* random subset of 1-8 of their symptoms (and a random share of
    their risk factors), instead of a few fixed copies. 25% of rows stay complete.
  * Age and sex as optional inputs: each has a "known" flag and is randomly
    hidden during training, so the model works with or without them.
  * Optional differential-diagnosis distillation (--ddx-weight): pulls the
    output toward DDXPlus's differential with a KL term. Off by default: in
    experiments (200k patients, 3 epochs) weight 0.2-0.5 did not improve top-1,
    lowered top-3 and made confidences worse-calibrated (ECE 0.017 -> 0.037).
  * Temperature calibration on the validation set so the confidence
    percentages shown to users are honest.

Training needs PyTorch (scripts/requirements-train.txt). The exported model
(models/disease_mlp.npz + disease_mlp.json) runs in plain NumPy in the
backend, so the API and Docker image do not depend on PyTorch.

The script compares itself against the current logistic-regression model on
the identical held-out test inputs and prints both; use --save to write the
artifacts (the backend prefers the MLP when they exist).
"""
import argparse
import json
import math
import os
import time

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PROCESSED = os.path.join(BASE, "datasets", "carebot_processed")
MODELS = os.path.join(BASE, "models")

# Age buckets used as one-hot inputs (upper bounds, inclusive).
AGE_BUCKETS = [1, 5, 17, 39, 64, 200]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load(split, limit=None, seed=0):
    d = np.load(os.path.join(PROCESSED, f"{split}.npz"))
    X = sparse.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=tuple(d["shape"]))
    y, age, sex, ddx = d["y"].astype(np.int64), d["age"], d["sex"], d["ddx"]
    if limit and limit < X.shape[0]:
        sel = np.sort(np.random.default_rng(seed).choice(X.shape[0], limit, replace=False))
        X, y, age, sex, ddx = X[sel], y[sel], age[sel], sex[sel], ddx[sel]
    return {
        "X": torch.from_numpy(X.toarray().astype(np.uint8)),  # dense uint8: ~250MB for 1M rows
        "y": torch.from_numpy(y),
        "age": torch.from_numpy(age.astype(np.float32)),
        "sex": torch.from_numpy(sex.astype(np.float32)),
        "ddx": torch.from_numpy(ddx.astype(np.float32)),
    }


def demographics(age, sex, age_known, sex_known):
    """[age/100, one-hot age bucket, age_known, is_female, sex_known] -> (B, 10)."""
    bounds = torch.tensor(AGE_BUCKETS, dtype=age.dtype)
    bucket = torch.searchsorted(bounds, age.contiguous())
    onehot = F.one_hot(bucket.clamp(max=len(AGE_BUCKETS) - 1), len(AGE_BUCKETS)).float()
    ak, sk = age_known.float(), sex_known.float()
    return torch.cat([
        (age / 100.0 * ak)[:, None], onehot * ak[:, None], ak[:, None],
        (sex * sk)[:, None], sk[:, None],
    ], dim=1)


def partial_inputs(X, symptom_mask, gen, kmin, kmax, p_full, rf_keep_max):
    """Randomly reduce each row to k of its symptoms (+ some risk factors).

    X: (B, F) float {0,1}. Rows chosen with prob p_full are left complete."""
    B = X.shape[0]
    present_sym = (X > 0) & symptom_mask
    scores = torch.rand(X.shape, generator=gen)
    scores = torch.where(present_sym, scores, torch.full_like(scores, -1.0))
    ranks = scores.argsort(dim=1, descending=True).argsort(dim=1)
    k = torch.randint(kmin, kmax + 1, (B, 1), generator=gen)
    keep_sym = present_sym & (ranks < k)
    rf_p = torch.rand((B, 1), generator=gen) * rf_keep_max
    keep_rf = (X > 0) & ~symptom_mask & (torch.rand(X.shape, generator=gen) < rf_p)
    reduced = (keep_sym | keep_rf).float()
    full = (torch.rand((B, 1), generator=gen) < p_full)
    return torch.where(full, X, reduced)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, h, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(h)
        self.fc1 = nn.Linear(h, h * 2)
        self.fc2 = nn.Linear(h * 2, h)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop(self.fc2(F.gelu(self.fc1(self.norm(x)), approximate="tanh")))


class DiseaseMLP(nn.Module):
    def __init__(self, n_in, n_out, hidden=512, blocks=3, dropout=0.15):
        super().__init__()
        self.inp = nn.Linear(n_in, hidden)
        self.blocks = nn.ModuleList(ResBlock(hidden, dropout) for _ in range(blocks))
        self.norm = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, n_out)

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        return self.out(self.norm(h))


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def fixed_scenarios(data, symptom_mask, seed):
    """Deterministic evaluation inputs (same idea as scripts/train_model.py)."""
    gen = torch.Generator().manual_seed(seed)
    X = data["X"].float()
    n = X.shape[0]
    known, unknown = torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
    return {
        "full": (X, unknown, unknown),
        "user_2_5": (partial_inputs(X, symptom_mask, gen, 2, 5, 0.0, 0.0), unknown, unknown),
        "user_2_5+age_sex": (partial_inputs(X, symptom_mask, gen, 2, 5, 0.0, 0.0), known, known),
        "user_3_6rf": (partial_inputs(X, symptom_mask, gen, 3, 6, 0.0, 1.0), unknown, unknown),
    }


@torch.no_grad()
def logits_for(model, X, data, age_known, sex_known, bs=8192):
    model.eval()
    out = []
    for i in range(0, X.shape[0], bs):
        demo = demographics(data["age"][i:i + bs], data["sex"][i:i + bs],
                            age_known[i:i + bs], sex_known[i:i + bs])
        out.append(model(torch.cat([X[i:i + bs], demo], dim=1)))
    return torch.cat(out)


def topk(logits_or_proba, y, k):
    top = torch.as_tensor(logits_or_proba).topk(k, dim=1).indices
    return float((top == y[:, None]).any(dim=1).float().mean())


def fit_temperature(logits, y):
    """Single scalar T minimizing validation NLL (simple 1-D search)."""
    best_t, best_nll = 1.0, float("inf")
    for t in np.exp(np.linspace(np.log(0.5), np.log(3.0), 60)):
        nll = float(F.cross_entropy(logits / t, y))
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


def ece(proba, y, bins=15):
    """Expected calibration error of the top-1 confidence."""
    conf, pred = proba.max(dim=1)
    correct = (pred == y).float()
    edges = torch.linspace(0, 1, bins + 1)
    err = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            err += m.float().mean() * abs(conf[m].mean() - correct[m].mean())
    return float(err)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--ddx-weight", type=float, default=0.0, help="weight of the differential-diagnosis KL term")
    ap.add_argument("--train-limit", type=int, default=None, help="subsample training patients (for quick experiments)")
    ap.add_argument("--val-limit", type=int, default=40_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save", action="store_true", help="write models/disease_mlp.{npz,json}")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)

    with open(os.path.join(BASE, "datasets", "symptoms_list.json"), encoding="utf-8") as f:
        features = json.load(f)
    with open(os.path.join(PROCESSED, "feature_metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(PROCESSED, "conditions.json"), encoding="utf-8") as f:
        conditions = json.load(f)
    symptom_mask = torch.tensor([meta[f]["group"] == "symptom" for f in features])
    n_feat, n_cls = len(features), len(conditions)

    t0 = time.time()
    train = load("train", args.train_limit, args.seed)
    val = load("validate", args.val_limit, args.seed)
    test = load("test")
    print(f"Loaded train={len(train['y']):,} val={len(val['y']):,} test={len(test['y']):,} "
          f"in {time.time() - t0:.0f}s")

    model = DiseaseMLP(n_feat + 10, n_cls, args.hidden, args.blocks, args.dropout)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: residual MLP hidden={args.hidden} blocks={args.blocks} params={n_params:,}")

    n = len(train["y"])
    steps_per_epoch = math.ceil(n / args.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch,
                                                pct_start=0.1)
    val_sc = fixed_scenarios(val, symptom_mask, seed=7)

    best_score, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        t_ep, tot = time.time(), 0.0
        for s in range(steps_per_epoch):
            idx = perm[s * args.batch:(s + 1) * args.batch]
            X = partial_inputs(train["X"][idx].float(), symptom_mask, gen, 1, 8, 0.25, 0.6)
            B = len(idx)
            age_known = torch.rand(B, generator=gen) < 0.5
            sex_known = torch.rand(B, generator=gen) < 0.5
            demo = demographics(train["age"][idx], train["sex"][idx], age_known, sex_known)
            logits = model(torch.cat([X, demo], dim=1))
            logp = F.log_softmax(logits, dim=1)
            loss = F.nll_loss(logp, train["y"][idx])
            if args.ddx_weight:
                loss = loss + args.ddx_weight * F.kl_div(logp, train["ddx"][idx], reduction="batchmean")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)

        accs = {}
        for name in ("full", "user_2_5"):
            Xv, ak, sk = val_sc[name]
            accs[name] = topk(logits_for(model, Xv, val, ak, sk), val["y"], 1)
        score = accs["user_2_5"] + 0.25 * accs["full"]
        flag = ""
        if score > best_score:
            best_score, flag = score, " *"
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        print(f"epoch {epoch:2d}  loss {tot / steps_per_epoch:.4f}  val full {accs['full']:.4f}  "
              f"val user_2_5 {accs['user_2_5']:.4f}  ({time.time() - t_ep:.0f}s){flag}", flush=True)

    model.load_state_dict(best_state)

    # Temperature calibration on validation partial inputs.
    Xv, ak, sk = val_sc["user_2_5"]
    T = fit_temperature(logits_for(model, Xv, val, ak, sk), val["y"])
    print(f"Calibrated temperature T={T:.3f}")

    # Head-to-head against the current logistic regression on identical inputs.
    logreg = joblib.load(os.path.join(MODELS, "disease_model.joblib"))
    test_sc = fixed_scenarios(test, symptom_mask, seed=11)
    results = {}
    print(f"\n{'test scenario':18s} {'MLP top1':>9s} {'top3':>7s} {'ECE':>6s} | {'LogReg top1':>11s} {'top3':>7s} {'ECE':>6s}")
    for name, (Xt, ak, sk) in test_sc.items():
        p_mlp = F.softmax(logits_for(model, Xt, test, ak, sk) / T, dim=1)
        p_lr = torch.from_numpy(logreg.predict_proba(Xt.numpy()))
        r = {"mlp": {"top1": topk(p_mlp, test["y"], 1), "top3": topk(p_mlp, test["y"], 3), "ece": ece(p_mlp, test["y"])},
             "logreg": {"top1": topk(p_lr, test["y"], 1), "top3": topk(p_lr, test["y"], 3), "ece": ece(p_lr, test["y"])}}
        results[name] = r
        print(f"{name:18s} {r['mlp']['top1']:9.4f} {r['mlp']['top3']:7.4f} {r['mlp']['ece']:6.3f} | "
              f"{r['logreg']['top1']:11.4f} {r['logreg']['top3']:7.4f} {r['logreg']['ece']:6.3f}")

    if not args.save:
        print("\n(not saved; re-run with --save to export models/disease_mlp.*)")
        return

    # Export for NumPy inference in backend/app/services/ml_service.py
    sd = {k: v.detach().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    np.savez_compressed(os.path.join(MODELS, "disease_mlp.npz"), **sd)
    with open(os.path.join(MODELS, "disease_mlp.json"), "w", encoding="utf-8") as f:
        json.dump({
            "architecture": "residual MLP: Linear -> N x [LayerNorm, Linear(h,2h), GELU(tanh), Linear(2h,h)] + skip "
                            "-> LayerNorm -> Linear",
            "hidden": args.hidden, "blocks": args.blocks, "temperature": T,
            "features": features, "classes": [c["name"] for c in conditions],
            "age_buckets": AGE_BUCKETS,
            "demographic_inputs": ["age/100", *[f"age_bucket<={b}" for b in AGE_BUCKETS], "age_known",
                                   "is_female", "sex_known"],
            "training": {k: v for k, v in vars(args).items() if k != "save"},
            "n_params": n_params,
            "test_results": results,
        }, f, indent=2)
    print("Saved models/disease_mlp.npz and models/disease_mlp.json")


if __name__ == "__main__":
    main()
