"""
CareBot AI - simulated evaluation of the chatbot's follow-up questioning

Each simulated conversation uses a held-out DDXPlus *test* patient: the
patient opens with ONE of their real symptoms, then answers the bot's yes/no
questions truthfully from their record (or, with --noise, gives a wrong
answer some of the time). Compares:

  info_gain   ask the most informative question (what the chatbot does)
  random      ask random (but sensible) questions, same budget
  none        predict from the opening symptom only

Usage:  python scripts/evaluate_chatbot.py --patients 1000 [--noise 0.1]
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import sparse

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(BASE, "backend"))
from app.services import inquiry_service as inq  # noqa: E402


def simulate(x_true, y, opening, strategy, rng, noise):
    lik = inq._load()
    features = lik["features"]
    positives, negatives, asked = [opening], [], []
    n_q = 0
    while True:
        post = inq.posterior(positives, negatives)
        if strategy == "none":
            break
        if strategy == "info_gain":
            q = inq.best_question(post, positives, negatives, asked)
            if inq.should_stop(post, n_q, q):
                break
            f = q["feature"]
        else:  # random
            if n_q >= inq.MAX_QUESTIONS:
                break
            pos = set(positives)
            pool = [f for f in features if f not in pos | set(negatives) | set(asked) and inq._askable(f, pos)]
            if not pool:
                break
            f = pool[rng.integers(len(pool))]
        answer = bool(x_true[lik["index"][f]])
        if noise and rng.random() < noise:
            answer = not answer
        (positives if answer else negatives).append(f)
        asked.append(f)
        n_q += 1
    order = np.argsort(-post)
    return order[0] == y, y in order[:3], n_q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=int, default=1000)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    d = np.load(os.path.join(BASE, "datasets", "carebot_processed", "test.npz"))
    X = sparse.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=tuple(d["shape"]))
    y = d["y"].astype(int)
    lik = inq._load()
    with open(os.path.join(BASE, "models", "feature_metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    symptom_idx = {i for i, f in enumerate(lik["features"]) if meta[f]["group"] == "symptom"}

    ids = rng.choice(X.shape[0], args.patients, replace=False)
    results = {s: [] for s in ("none", "random", "info_gain")}
    for n, i in enumerate(ids, 1):
        row = X[i].toarray()[0]
        present = [j for j in np.flatnonzero(row) if j in symptom_idx]
        if not present:
            continue
        opening = lik["features"][present[rng.integers(len(present))]]
        for s in results:
            results[s].append(simulate(row, y[i], opening, s, np.random.default_rng(int(i)), args.noise))
        if n % 200 == 0:
            print(f"  {n}/{args.patients}", flush=True)

    print(f"\n{len(results['none'])} simulated conversations, answer noise {args.noise:.0%}")
    print(f"{'strategy':12s} {'top-1':>7s} {'top-3':>7s} {'avg questions':>14s}")
    for s, r in results.items():
        a = np.array(r, dtype=float)
        print(f"{s:12s} {a[:, 0].mean():7.3f} {a[:, 1].mean():7.3f} {a[:, 2].mean():14.1f}")


if __name__ == "__main__":
    main()
