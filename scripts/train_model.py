"""
CareBot AI - Disease Prediction Model Training (DDXPlus)

Trains the symptom -> condition classifier on the DDXPlus dataset
(1.29M synthetic patients, 49 conditions; see scripts/prepare_ddxplus.py).

Why the augmentation step matters
---------------------------------
Each DDXPlus patient carries ~11 findings (symptoms + risk factors), but a
real CareBot user typically enters only 2-5 symptoms. A model trained only on
complete patients scores ~99.5% on complete patients yet drops to ~66% top-1
on short symptom lists. So every training patient is also added as sparse
copies (a random 2-6 of their symptoms, plus ~30% of their risk factors),
which lifts realistic-input accuracy substantially without hurting the
complete-patient score.

Evaluation uses the official DDXPlus *test* split (never seen in training)
and reports three scenarios:
  full        all of the patient's findings
  user_2_5    2-5 random symptoms, no risk factors  (typical CareBot input)
  user_3_6rf  3-6 random symptoms + ~50% of risk factors

Outputs (models/):
  disease_model.joblib, label_encoder.joblib, symptoms_list.json,
  model_metrics.json, feature_metadata.json
"""
import json
import os
import shutil
import time

import joblib
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PROCESSED = os.path.join(BASE, "datasets", "carebot_processed")
MODELS = os.path.join(BASE, "models")
SEED = 42
N_SPARSE_COPIES = 2

rng = np.random.default_rng(SEED)


def load(split):
    d = np.load(os.path.join(PROCESSED, f"{split}.npz"))
    X = sparse.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=tuple(d["shape"]))
    return X, d["y"].astype(np.int64)


def sparsify(X, symptom_mask, kmin, kmax, keep_risk_factors):
    """Simulate partial user input: keep k random symptoms per patient and
    each risk factor with probability `keep_risk_factors`."""
    rows, cols = [], []
    for i in range(X.shape[0]):
        idx = X.indices[X.indptr[i]:X.indptr[i + 1]]
        sym, risk = idx[symptom_mask[idx]], idx[~symptom_mask[idx]]
        k = min(len(sym), int(rng.integers(kmin, kmax + 1)))
        chosen = list(rng.choice(sym, k, replace=False)) if k else []
        if keep_risk_factors and len(risk):
            chosen += list(risk[rng.random(len(risk)) < keep_risk_factors])
        rows.extend([i] * len(chosen))
        cols.extend(chosen)
    return sparse.csr_matrix((np.ones(len(rows), np.uint8), (rows, cols)), shape=X.shape)


def topk_accuracy(proba, y, k):
    top = np.argsort(proba, axis=1)[:, -k:]
    return float((top == y[:, None]).any(axis=1).mean())


def main():
    with open(os.path.join(BASE, "datasets", "symptoms_list.json"), encoding="utf-8") as f:
        features = json.load(f)
    with open(os.path.join(PROCESSED, "feature_metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(PROCESSED, "conditions.json"), encoding="utf-8") as f:
        conditions = json.load(f)
    symptom_mask = np.array([meta[f]["group"] == "symptom" for f in features])

    print("Loading DDXPlus + CareBot extension (processed)...")
    X_train, y_train = load("train")
    X_test, y_test = load("test")

    print(f"Augmenting: {X_train.shape[0]:,} patients + {N_SPARSE_COPIES} sparse copies each...")
    parts = [X_train] + [sparsify(X_train, symptom_mask, 2, 6, 0.3) for _ in range(N_SPARSE_COPIES)]
    X_aug = sparse.vstack(parts).tocsr().astype(np.float32)
    y_aug = np.tile(y_train, N_SPARSE_COPIES + 1)

    print(f"Training LogisticRegression on {X_aug.shape[0]:,} rows x {X_aug.shape[1]} features, "
          f"{len(conditions)} conditions...")
    t0 = time.time()
    clf = LogisticRegression(C=1.0, max_iter=500, random_state=SEED)
    clf.fit(X_aug, y_aug)
    print(f"  done in {time.time() - t0:.0f}s")

    scenarios = {
        "full": X_test,
        "user_2_5": sparsify(X_test, symptom_mask, 2, 5, 0.0),
        "user_3_6rf": sparsify(X_test, symptom_mask, 3, 6, 0.5),
    }
    metrics = {}
    for name, X in scenarios.items():
        proba = clf.predict_proba(X.astype(np.float32))
        metrics[name] = {"top1": topk_accuracy(proba, y_test, 1), "top3": topk_accuracy(proba, y_test, 3)}
        print(f"  test[{name:10s}] top-1 {metrics[name]['top1']:.4f}   top-3 {metrics[name]['top3']:.4f}")
        if name == "user_2_5":
            report = classification_report(
                y_test, proba.argmax(axis=1), target_names=[c["name"] for c in conditions],
                output_dict=True, zero_division=0)

    # Persist artifacts in the shape backend/app/services/ml_service.py expects.
    le = LabelEncoder()
    le.classes_ = np.array([c["name"] for c in conditions], dtype=object)
    os.makedirs(MODELS, exist_ok=True)
    joblib.dump(clf, os.path.join(MODELS, "disease_model.joblib"), compress=3)
    joblib.dump(le, os.path.join(MODELS, "label_encoder.joblib"), compress=3)
    shutil.copy(os.path.join(BASE, "datasets", "symptoms_list.json"), os.path.join(MODELS, "symptoms_list.json"))
    shutil.copy(os.path.join(PROCESSED, "feature_metadata.json"), os.path.join(MODELS, "feature_metadata.json"))

    weakest = sorted(((k, v["f1-score"]) for k, v in report.items() if k in le.classes_), key=lambda kv: kv[1])[:8]
    with open(os.path.join(MODELS, "model_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({
            "dataset": "DDXPlus (Fansi Tchango et al., NeurIPS 2022), CC-BY 4.0, extended with 12 knowledge-based CareBot conditions (scripts/build_extended_dataset.py)",
            "model": "LogisticRegression (multinomial), trained with sparse-symptom augmentation",
            "n_classes": len(conditions),
            "n_features": len(features),
            "n_train_patients": int(X_train.shape[0]),
            "n_train_rows_after_augmentation": int(X_aug.shape[0]),
            "n_test_patients": int(X_test.shape[0]),
            "test_metrics": metrics,
            "metric_notes": {
                "full": "all findings of each test patient (DDXPlus is simulated, so this is optimistic)",
                "user_2_5": "2-5 random symptoms, no risk factors - closest to real CareBot usage",
                "user_3_6rf": "3-6 random symptoms plus about half of the risk factors",
            },
            "weakest_conditions_f1_user_2_5": {k: round(v, 3) for k, v in weakest},
        }, f, indent=2)
    print("Saved model artifacts to models/")


if __name__ == "__main__":
    main()
