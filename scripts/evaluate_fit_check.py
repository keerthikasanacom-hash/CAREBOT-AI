"""
CareBot AI - evaluate the "symptoms don't fit any known condition" warning

Two measurements, using the backend's own prediction code:

  false alarms  held-out test patients whose condition the model DOES know,
                entering 2-5 of their symptoms: how often is the warning shown?
  detection     "unknown illness" simulation - for each condition in turn,
                patients of that condition are scored by a model view that
                pretends the condition does not exist (its probability is
                removed and the top 3 of the remaining conditions are used).
                How often does the warning fire?

Usage: python scripts/evaluate_fit_check.py [--patients 3000]
"""
import argparse
import os
import sys

import numpy as np
from scipy import sparse

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(BASE, "backend"))
from app.services import ml_service  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    d = np.load(os.path.join(BASE, "datasets", "carebot_processed", "test.npz"))
    X = sparse.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=tuple(d["shape"]))
    y = d["y"].astype(int)
    feats = ml_service.get_known_symptoms()
    classes = ml_service._classes
    from app.services import inquiry_service
    meta = inquiry_service._load()["meta"]
    is_sym = np.array([meta[f]["group"] == "symptom" for f in feats])

    alarms, missed, n = 0, 0, 0
    for i in rng.choice(X.shape[0], args.patients, replace=False):
        idx = X.indices[X.indptr[i]:X.indptr[i + 1]]
        sym = idx[is_sym[idx]]
        if len(sym) == 0:
            continue
        chosen = [feats[j] for j in rng.choice(sym, min(len(sym), int(rng.integers(2, 6))), replace=False)]
        res = ml_service.predict_disease(chosen)
        n += 1
        alarms += res["fit_warning"] is not None
        # Unknown-illness view: drop the true condition from the candidates.
        vec = np.zeros((1, len(feats)), np.float32)
        for c in chosen:
            vec[0, feats.index(c)] = 1
        proba = ml_service._mlp_proba(vec, None, None) if ml_service._model == "mlp" else \
            ml_service._model.predict_proba(vec)[0]
        proba[y[i]] = -1
        others = [classes[k] for k in np.argsort(proba)[::-1][:3]]
        missed += ml_service.fit_warning(chosen, others) is None
    print(f"{n} test patients (2-5 symptoms each)")
    print(f"  false-alarm rate (condition known):          {alarms / n:.1%}")
    print(f"  detection rate (condition hidden from model): {1 - missed / n:.1%}")


if __name__ == "__main__":
    main()
