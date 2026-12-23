"""
CareBot AI - symptom likelihoods for the chatbot's follow-up questions

Computes P(feature present | condition) for every DDXPlus feature and
condition from the 1.03M training patients (Laplace-smoothed). The chatbot
(backend/app/services/inquiry_service.py) uses this table to
  * pick the most informative yes/no question to ask next, and
  * account for symptoms the user says they do NOT have.

Output: models/symptom_likelihoods.npz  (p_feature_given_condition, prior,
        features, classes) - must match models/disease_mlp.json ordering.
"""
import json
import os

import numpy as np
from scipy import sparse

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PROCESSED = os.path.join(BASE, "datasets", "carebot_processed")


def main():
    d = np.load(os.path.join(PROCESSED, "train.npz"))
    X = sparse.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=tuple(d["shape"]))
    y = d["y"].astype(np.int64)
    with open(os.path.join(BASE, "datasets", "symptoms_list.json"), encoding="utf-8") as f:
        features = json.load(f)
    with open(os.path.join(PROCESSED, "conditions.json"), encoding="utf-8") as f:
        classes = [c["name"] for c in json.load(f)]

    n_cls = len(classes)
    onehot = sparse.csr_matrix((np.ones(len(y)), (y, np.arange(len(y)))), shape=(n_cls, len(y)))
    counts = np.asarray((onehot @ X).todense(), dtype=np.float64)        # (classes, features)
    totals = np.bincount(y, minlength=n_cls).astype(np.float64)[:, None]
    p = (counts + 1.0) / (totals + 2.0)                                    # Laplace smoothing
    prior = (totals[:, 0] / totals.sum()).astype(np.float32)

    np.savez_compressed(os.path.join(BASE, "models", "symptom_likelihoods.npz"),
                        p_feature_given_condition=p.astype(np.float32), prior=prior,
                        features=np.array(features), classes=np.array(classes))
    print(f"Saved models/symptom_likelihoods.npz  ({n_cls} conditions x {len(features)} features)")
    i = classes.index("Possible Heart Attack (NSTEMI / STEMI)")
    top = np.argsort(-p[i])[:6]
    print("e.g. heart attack:", ", ".join(f"{features[j]} {p[i, j]:.2f}" for j in top))


if __name__ == "__main__":
    main()
