"""
Adaptive symptom inquiry for the chatbot (DDXPlus-based).

Given what the user has confirmed (positives) and denied (negatives), this
module
  1. computes a probability for each of the 49 conditions:
         P(d) ∝ MLP(d | positives, age, sex) × Π_{f denied} (1 - P(f | d))
     The MLP (ml_service) handles present symptoms; denied symptoms are folded
     in with per-condition symptom frequencies measured on 1.03M DDXPlus
     training patients (models/symptom_likelihoods.npz, from
     scripts/build_symptom_likelihoods.py). Frequencies are clipped (P_CLIP)
     so one mistaken answer can't rule a condition out entirely.
  2. picks the yes/no question with the largest expected information gain
     (largest expected drop in entropy over the conditions), and
  3. decides when to stop asking.

Evaluated by simulating conversations with held-out DDXPlus test patients:
see scripts/evaluate_chatbot.py.
"""
import json
from typing import Dict, List, Optional

import numpy as np

from app.core.config import settings
from app.services import ml_service

MAX_QUESTIONS = 8          # follow-up questions per conversation
MIN_QUESTIONS = 3          # ask at least this many (unless emergency) - limits damage from one wrong answer
STOP_CONFIDENCE = 0.90     # stop once the top condition is this likely
EMERGENCY_STOP = 0.50      # stop at once if an emergency condition is this likely
MIN_INFO_GAIN = 0.01       # bits; below this a question isn't worth asking
# Symptom frequencies are clipped so one mistaken answer can't rule a
# condition out. Tuned by simulation (scripts/evaluate_chatbot.py --noise 0.1):
# min 3 questions + stop at 0.90 + clip 0.08 beat the alternatives on both
# truthful and noisy answers.
P_CLIP = (0.08, 0.92)

_lik = None


def _load():
    global _lik
    if _lik is not None:
        return _lik
    data = np.load(settings.MODELS_DIR / "symptom_likelihoods.npz")
    features = list(data["features"])
    classes = list(data["classes"])
    if features != ml_service.get_known_symptoms():
        raise RuntimeError("symptom_likelihoods.npz does not match the model's features; "
                           "re-run scripts/build_symptom_likelihoods.py")
    with open(settings.MODELS_DIR / "feature_metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    p = np.clip(data["p_feature_given_condition"].astype(np.float64), *P_CLIP)
    _lik = {
        "p": p,                                    # (conditions, features), clipped for questioning
        "p_raw": data["p_feature_given_condition"].astype(np.float64),
        "features": features,
        "index": {f: i for i, f in enumerate(features)},
        "classes": classes,
        "meta": meta,
    }
    return _lik


# ---------------------------------------------------------------------------
# Question wording
# ---------------------------------------------------------------------------
_REGION_TEXT = {
    "ear": "ear", "eye": "eye", "throat": "throat", "mouth_or_jaw": "mouth or jaw",
    "face_or_sinus": "face or sinuses", "head": "head", "neck": "neck", "back": "back",
    "chest": "chest", "abdomen": "tummy (abdomen)", "groin_or_pelvis": "groin or pelvis",
    "arm_or_shoulder": "arm or shoulder", "leg_or_foot": "leg or foot",
}
_CUSTOM_QUESTIONS = {
    "pain_burning": "Does the pain feel like burning?",
    "pain_sharp": "Is the pain sharp or stabbing, like a knife?",
    "pain_pressure_or_heavy": "Does the pain feel heavy, like pressure or a weight?",
    "pain_cramping": "Does the pain feel like cramps?",
    "pain_throbbing": "Is the pain throbbing or pulsing?",
    "pain_pulling": "Does the pain feel like pulling or tugging?",
    "severe_pain": "Is the pain severe - 7 or more out of 10?",
    "sudden_onset_pain": "Did the pain come on suddenly?",
    "itchy_rash": "Is the rash itchy?",
    "swollen_rash": "Is the rash raised or swollen?",
    "peeling_skin": "Is the skin peeling?",
    "large_skin_lesion": "Is the rash or spot bigger than 1 cm?",
    "swelling_legs_or_feet": "Are your legs, ankles or feet swollen?",
    "swelling_face": "Is your face swollen?",
    "swelling_mouth_or_lips": "Are your lips, mouth or tongue swollen?",
    "swelling_throat": "Does your throat feel swollen or tight?",
    "swelling_neck": "Is your neck swollen?",
    "recent_travel_abroad": "Have you travelled to another country in the last 4 weeks?",
    "recent_travel_africa": "Was that trip to Africa?",
    "recent_travel_latin_america": "Was that trip to Central or South America?",
    "recent_travel_asia": "Was that trip to Asia?",
    "whooping_cough": "Do you have coughing fits that end with a 'whoop' sound when you breathe in?",
    "loss_of_appetite_or_early_fullness": "Have you lost your appetite, or do you get full more quickly than usual?",
    "pain": "Do you have pain anywhere that's related to how you're feeling?",
}


def question_for(feature: str) -> str:
    if feature in _CUSTOM_QUESTIONS:
        return _CUSTOM_QUESTIONS[feature]
    if feature.startswith("pain_radiates_to_"):
        return f"Does the pain spread to your {_REGION_TEXT[feature[len('pain_radiates_to_'):]]}?"
    if feature.startswith("pain_") and feature[5:] in _REGION_TEXT:
        return f"Do you have pain in your {_REGION_TEXT[feature[5:]]}?"
    q = _load()["meta"].get(feature, {}).get("question")
    return q.replace("then usually", "than usual") if q else f"Do you have {feature.replace('_', ' ')}?"


def _askable(feature: str, positives: set) -> bool:
    """Follow-up details only make sense after their parent was confirmed."""
    has_pain = "pain" in positives or any(
        p.startswith("pain_") and p[5:] in _REGION_TEXT for p in positives)
    if feature.startswith("pain_radiates_to_") or feature in (
            "pain_burning", "pain_sharp", "pain_pressure_or_heavy", "pain_cramping",
            "pain_throbbing", "pain_pulling", "severe_pain", "sudden_onset_pain",
            "pain_worse_on_deep_breath", "pain_worse_with_movement", "pain_better_leaning_forward",
            "pain_worse_with_cough_or_straining"):
        return has_pain
    if feature in ("itchy_rash", "swollen_rash", "peeling_skin", "large_skin_lesion", "blister_rash",
                   "rash_spreads_from_face_down"):
        return "skin_rash_or_lesion" in positives
    if feature in ("high_fever", "fever_comes_and_goes", "fever_over_a_week"):
        return "fever" in positives
    if feature in ("headache_one_side", "visual_aura", "sensitivity_to_sound"):
        return "pain_head" in positives
    if feature.startswith("recent_travel_") and feature != "recent_travel_abroad":
        return "recent_travel_abroad" in positives
    if feature == "pain":  # redundant once a pain location is known
        return not has_pain
    return True


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def posterior(positives: List[str], negatives: List[str],
              age: Optional[float] = None, sex: Optional[str] = None) -> np.ndarray:
    """Probability of each condition (ordered like ml_service classes)."""
    lik = _load()
    if positives:
        base = np.array([0.0] * len(lik["classes"]))
        pred = ml_service.predict_disease(positives, top_k=len(lik["classes"]), age=age, sex=sex)
        name_to_i = {c: i for i, c in enumerate(lik["classes"])}
        for p in pred["predictions"]:
            base[name_to_i[p["disease"]]] = p["confidence"] / 100.0
        base = np.maximum(base, 1e-6)
    else:
        base = np.ones(len(lik["classes"]))
    log_post = np.log(base / base.sum())
    for f in negatives:
        j = lik["index"].get(f)
        if j is not None:
            log_post += np.log(1.0 - lik["p"][:, j])
    post = np.exp(log_post - log_post.max())
    return post / post.sum()


def _entropy(p: np.ndarray) -> np.ndarray:
    return -(p * np.log2(np.clip(p, 1e-12, 1))).sum(axis=-1)


def best_question(post: np.ndarray, positives: List[str], negatives: List[str],
                  asked: List[str]) -> Optional[Dict]:
    """The yes/no question with the highest expected information gain."""
    lik = _load()
    pos = set(positives)
    skip = pos | set(negatives) | set(asked)
    candidates = [j for j, f in enumerate(lik["features"]) if f not in skip and _askable(f, pos)]
    if not candidates:
        return None
    P = lik["p"][:, candidates]                         # (C, K)
    p_yes = post @ P                                    # (K,)
    post_yes = post[:, None] * P / np.clip(p_yes, 1e-12, None)
    post_no = post[:, None] * (1 - P) / np.clip(1 - p_yes, 1e-12, None)
    expected = p_yes * _entropy(post_yes.T) + (1 - p_yes) * _entropy(post_no.T)
    gain = _entropy(post) - expected
    k = int(np.argmax(gain))
    feature = lik["features"][candidates[k]]
    return {"feature": feature, "question": question_for(feature), "info_gain": float(gain[k])}


def should_stop(post: np.ndarray, n_questions: int, next_q: Optional[Dict]) -> Optional[str]:
    lik = _load()
    top = int(np.argmax(post))
    for i in np.argsort(-post)[:3]:
        info = ml_service.get_disease_info(lik["classes"][i])
        if info.get("urgency") == "emergency" and post[i] >= EMERGENCY_STOP:
            return "emergency"
    if next_q is not None and next_q["info_gain"] >= MIN_INFO_GAIN and n_questions < MIN_QUESTIONS:
        return None
    if post[top] >= STOP_CONFIDENCE:
        return "confident"
    if n_questions >= MAX_QUESTIONS:
        return "max_questions"
    if next_q is None or next_q["info_gain"] < MIN_INFO_GAIN:
        return "no_useful_question"
    return None


def top_conditions(post: np.ndarray, k: int = 3) -> List[Dict]:
    classes = _load()["classes"]
    return [{"disease": classes[i], "confidence": round(float(post[i]) * 100, 2)}
            for i in np.argsort(-post)[:k]]
