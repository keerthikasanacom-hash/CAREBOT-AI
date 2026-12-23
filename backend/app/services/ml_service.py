"""
Disease Prediction Module (Module 1)

Predicts the most probable conditions from a list of symptom/risk-factor
identifiers: the DDXPlus feature set (scripts/prepare_ddxplus.py) plus the
CareBot extension features and conditions (scripts/build_extended_dataset.py).

Two interchangeable models are supported, chosen at load time:

  1. Deep model (preferred): a residual MLP trained with PyTorch by
     scripts/train_deep_model.py and exported to models/disease_mlp.{npz,json}.
     Inference runs here in plain NumPy, so the API does not need PyTorch.
     Accepts optional age and sex.
  2. Fallback: the scikit-learn logistic regression from scripts/train_model.py
     (models/disease_model.joblib), used when the MLP files are absent.
"""
import json
import math
from typing import List, Optional

import joblib
import numpy as np

from app.core.config import settings
from app.services.safety_service import EMERGENCY_MESSAGE, has_red_flag

_model = None          # "mlp" or the sklearn estimator; also the "loaded" flag
_mlp: dict = {}        # MLP weights + config when the deep model is in use
_classes: List[str] = []
_symptoms: List[str] = []
_symptom_index: dict = {}
_disease_info: dict = {}

# A High-severity condition (heart attack, pulmonary embolism, ...) anywhere in
# the top 3 with at least this probability makes the overall risk High, even
# if a milder condition is ranked first.
HIGH_SEVERITY_ALERT_CONFIDENCE = 0.25

# "Doesn't fit" check: a reported symptom is unexplained when it occurs in
# fewer than FIT_MIN_LIKELIHOOD of patients with ANY of the top-3 conditions
# (P(symptom | condition) from models/symptom_likelihoods.npz). The model
# always ranks its known conditions, so this is how CareBot says "none of
# these may be right". Thresholds tuned for a low false-alarm rate on held-out
# test patients (see scripts/evaluate_fit_check.py).
FIT_MIN_LIKELIHOOD = 0.03
FIT_MIN_UNEXPLAINED = 1
FIT_MIN_UNEXPLAINED_SHARE = 0.34
_FIT_IGNORE = {"pain", "swelling", "skin_rash_or_lesion"}  # generic parents of more specific symptoms


def _load():
    global _model, _mlp, _classes, _symptoms, _symptom_index, _disease_info
    if _model is not None:
        return

    mlp_weights = settings.MODELS_DIR / "disease_mlp.npz"
    mlp_config = settings.MODELS_DIR / "disease_mlp.json"
    model_path = settings.MODELS_DIR / "disease_model.joblib"
    info_path = settings.DATASETS_DIR / "disease_info.json"

    with open(info_path, encoding="utf-8") as f:
        _disease_info = json.load(f)

    if mlp_weights.exists() and mlp_config.exists():
        with open(mlp_config, encoding="utf-8") as f:
            cfg = json.load(f)
        with np.load(mlp_weights) as w:
            _mlp = {"cfg": cfg, "w": {k: w[k] for k in w.files}}
        _symptoms, _classes = cfg["features"], cfg["classes"]
        model = "mlp"
    elif model_path.exists():
        with open(settings.MODELS_DIR / "symptoms_list.json", encoding="utf-8") as f:
            _symptoms = json.load(f)
        _classes = list(joblib.load(settings.MODELS_DIR / "label_encoder.joblib").classes_)
        model = joblib.load(model_path)
    else:
        raise RuntimeError(
            "Model artifacts not found. Run `python scripts/train_deep_model.py --save` "
            "(or `python scripts/train_model.py`) from the project root before starting the API."
        )
    _symptom_index = {s: i for i, s in enumerate(_symptoms)}
    _model = model  # assigned last: it is the "loaded" flag


def model_name() -> str:
    _load()
    return "deep_mlp" if _model == "mlp" else "logistic_regression"


def get_known_symptoms() -> List[str]:
    _load()
    return _symptoms


def get_disease_info(disease: str) -> dict:
    _load()
    return _disease_info.get(disease, {
        "description": "No additional information available for this condition.",
        "urgency": "soon",
        "precautions": ["Consult a healthcare professional for guidance."],
        "home_remedies": [],
        "specialty": "General Medicine",
        "severity": "Medium",
    })


def condition_detail(disease: str, confidence: float) -> dict:
    """Structured guidance for one condition, shaped like schemas.ConditionDetail."""
    info = get_disease_info(disease)
    return {
        "disease": disease,
        "confidence": confidence,
        "description": info.get("description", ""),
        "typical_course": info.get("typical_course"),
        "urgency": info.get("urgency", "soon"),
        "do_now": info.get("precautions", []),
        "home_remedies": info.get("home_remedies", []),
        "avoid": info.get("avoid", []),
        "see_doctor_if": info.get("see_doctor_if", []),
        "emergency_signs": info.get("emergency_signs", []),
        "specialty": info.get("specialty", "General Medicine"),
        "severity": info.get("severity", "Medium"),
    }


# ---------------------------------------------------------------------------
# NumPy forward pass for the exported PyTorch MLP (mirrors DiseaseMLP in
# scripts/train_deep_model.py exactly).
# ---------------------------------------------------------------------------
def _layer_norm(x, w, b, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def _gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def _linear(x, w, prefix):
    return x @ w[f"{prefix}.weight"].T + w[f"{prefix}.bias"]


def _demographics(age: Optional[float], sex: Optional[str]) -> np.ndarray:
    """[age/100, one-hot age bucket, age_known, is_female, sex_known]."""
    buckets = _mlp["cfg"]["age_buckets"]
    onehot = np.zeros(len(buckets), dtype=np.float32)
    age_known = age is not None
    if age_known:
        onehot[min(int(np.searchsorted(buckets, age, side="left")), len(buckets) - 1)] = 1.0
    sex_known = sex in ("male", "female")
    return np.concatenate([
        [age / 100.0 if age_known else 0.0], onehot, [float(age_known)],
        [1.0 if sex == "female" else 0.0], [float(sex_known)],
    ]).astype(np.float32)


def _mlp_proba(x: np.ndarray, age: Optional[float], sex: Optional[str]) -> np.ndarray:
    w, cfg = _mlp["w"], _mlp["cfg"]
    h = _linear(np.concatenate([x[0], _demographics(age, sex)])[None, :], w, "inp")
    for i in range(cfg["blocks"]):
        p = f"blocks.{i}"
        z = _layer_norm(h, w[f"{p}.norm.weight"], w[f"{p}.norm.bias"])
        h = h + _linear(_gelu_tanh(_linear(z, w, f"{p}.fc1")), w, f"{p}.fc2")
    logits = _linear(_layer_norm(h, w["norm.weight"], w["norm.bias"]), w, "out")[0]
    logits = logits / cfg.get("temperature", 1.0)
    e = np.exp(logits - logits.max())
    return e / e.sum()


# ---------------------------------------------------------------------------
def unexplained_symptoms(symptoms: List[str], diseases: List[str]) -> List[str]:
    """Reported symptoms (not risk factors) that are rare in all of `diseases`."""
    from app.services import inquiry_service  # local import: inquiry_service imports this module

    try:
        lik = inquiry_service._load()
    except (FileNotFoundError, OSError):
        return []
    feat_idx = {f: i for i, f in enumerate(lik["features"])}
    cls_idx = {c: i for i, c in enumerate(lik["classes"])}
    rows = [cls_idx[d] for d in diseases if d in cls_idx]
    if not rows:
        return []
    out = []
    for s in dict.fromkeys(symptoms):
        j = feat_idx.get(s)
        if j is None or s in _FIT_IGNORE or lik["meta"].get(s, {}).get("group") != "symptom":
            continue
        if lik["p_raw"][rows, j].max() < FIT_MIN_LIKELIHOOD:
            out.append(s)
    return out


def fit_warning(symptoms: List[str], diseases: List[str]) -> Optional[str]:
    """User-facing note when the reported symptoms don't match the predicted conditions well."""
    from app.services import inquiry_service

    meta = {}
    try:
        meta = inquiry_service._load()["meta"]
    except (FileNotFoundError, OSError):
        pass
    n_sym = sum(1 for s in set(symptoms) if meta.get(s, {}).get("group") == "symptom" and s not in _FIT_IGNORE)
    odd = unexplained_symptoms(symptoms, diseases)
    if n_sym == 0 or len(odd) < FIT_MIN_UNEXPLAINED or len(odd) / n_sym < FIT_MIN_UNEXPLAINED_SHARE:
        return None
    names = ", ".join(o.replace("_", " ") for o in odd)
    return (f"Some of your symptoms ({names}) are unusual for all of these conditions. Your illness may be "
            f"something CareBot doesn't know about, so treat these results with extra caution and consider "
            f"seeing a doctor.")


def _risk_level(predictions: List[dict]) -> str:
    """Overall risk shown to the user.

    Starts from the top condition's clinical severity, then escalates to High
    if any High-severity condition in the top 3 is at least
    HIGH_SEVERITY_ALERT_CONFIDENCE likely: a 30% chance of a heart attack
    matters more than a 60% chance of a cold."""
    rank = {"Low": 0, "Medium": 1, "High": 2}
    top_severity = get_disease_info(predictions[0]["disease"]).get("severity", "Medium")
    level = rank.get(top_severity, 1)
    for p in predictions:
        if (get_disease_info(p["disease"]).get("severity") == "High"
                and p["confidence"] / 100 >= HIGH_SEVERITY_ALERT_CONFIDENCE):
            level = 2
    return ["Low", "Medium", "High"][level]


def assess_disease(symptoms: List[str], age=None, sex=None) -> dict:
    """User-facing screening before model inference; offline scoring stays unchanged."""
    normalized = [s.strip().lower().replace(" ", "_") for s in symptoms]
    if has_red_flag(normalized):
        return {
            "predictions": [], "top_prediction": "Assessment deferred",
            "risk_level": "High", "description": EMERGENCY_MESSAGE,
            "precautions": [EMERGENCY_MESSAGE], "home_remedies": [],
            "specialty": "Emergency Medicine",
        }
    return predict_disease(symptoms, age=age, sex=sex)


def predict_disease(
    symptoms: List[str],
    top_k: int = 3,
    age: Optional[float] = None,
    sex: Optional[str] = None,
) -> dict:
    """Predict the top-k conditions for a list of symptom identifiers.

    `age` (years) and `sex` ("male"/"female") are optional and only used by
    the deep model."""
    _load()

    input_vector = np.zeros((1, len(_symptoms)), dtype=np.float32)
    matched = 0
    for s in symptoms:
        idx = _symptom_index.get(s.strip().lower().replace(" ", "_"))
        if idx is not None and input_vector[0, idx] == 0:
            input_vector[0, idx] = 1
            matched += 1

    if matched == 0:
        return {
            "predictions": [],
            "top_prediction": "Unknown",
            "risk_level": "Unknown",
            "description": "No recognized symptoms were provided. Please select from the known symptom list.",
            "precautions": ["An assessment is not possible from these inputs. Select recognized symptoms or consult a healthcare professional."],
            "home_remedies": [],
            "specialty": "General Medicine",
        }

    if _model == "mlp":
        proba = _mlp_proba(input_vector, age, sex)
    else:
        proba = _model.predict_proba(input_vector)[0]
    top_idx = np.argsort(proba)[-top_k:][::-1]

    predictions = [
        {"disease": _classes[i], "confidence": round(float(proba[i]) * 100, 2)}
        for i in top_idx
        if proba[i] > 0
    ]
    if not predictions:
        predictions = [{"disease": _classes[top_idx[0]], "confidence": round(float(proba[top_idx[0]]) * 100, 2)}]

    top = predictions[0]
    info = get_disease_info(top["disease"])
    risk = _risk_level(predictions)
    known = [s.strip().lower().replace(" ", "_") for s in symptoms]

    return {
        "predictions": predictions,
        "top_prediction": top["disease"],
        "risk_level": risk,
        "description": info["description"],
        "precautions": info["precautions"],
        "home_remedies": info.get("home_remedies", []),
        "specialty": info.get("specialty", "General Medicine"),
        "condition_details": [condition_detail(p["disease"], p["confidence"]) for p in predictions],
        "fit_warning": fit_warning(known, [p["disease"] for p in predictions]),
    }
