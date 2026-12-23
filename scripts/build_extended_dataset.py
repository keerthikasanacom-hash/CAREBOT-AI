"""
CareBot AI - extend DDXPlus with common conditions it does not cover

DDXPlus (49 conditions) was built for a North-American setting and has no
dengue, malaria, typhoid, migraine, UTI, gastroenteritis, etc. No open
dataset of real patients exists for these, so this script follows the same
method DDXPlus itself used: a *knowledge base* of how often each symptom /
risk factor occurs in each condition, from which synthetic patients are
sampled.

  * The symptom frequencies below are approximate values written from public
    clinical descriptions (WHO fact sheets, CDC clinical pages, NHS
    condition pages, standard textbooks). They are hand-authored estimates,
    not measurements from patient records - state this when presenting
    results.
  * New conditions get ~20k training patients each (similar to a DDXPlus
    condition) plus validation / test patients.
  * New features (e.g. "pain behind the eyes", "burning when urinating",
    "lives in a malaria/dengue area") did not exist in DDXPlus, so DDXPlus
    patients never answered them. Leaving them all at 0 would teach the model
    that e.g. joint pain *only* occurs in the new diseases. Instead each new
    feature gets a plausible background rate in DDXPlus patients, raised for
    the DDXPlus conditions where it is known to occur (e.g. joint pain in
    influenza, sensitivity to light in cluster headache).
  * Feature hierarchy is kept consistent with DDXPlus: any pain location /
    character implies "pain", rash details imply "skin_rash_or_lesion",
    swelling sites imply "swelling", trip regions imply "recent_travel_abroad".

Output (same format as datasets/ddxplus_processed/):
  datasets/carebot_processed/{train,validate,test}.npz, conditions.json,
  feature_metadata.json, symptoms_list.json
  datasets/symptoms_list.json (updated to the extended feature list)
"""
import json
import os
import shutil

import numpy as np
from scipy import sparse

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SRC = os.path.join(BASE, "datasets", "ddxplus_processed")
OUT = os.path.join(BASE, "datasets", "carebot_processed")
SEED = 2026
N_PER_SPLIT = {"train": 20_000, "validate": 2_500, "test": 2_600}

# ---------------------------------------------------------------------------
# New features: name -> (group, question)
# ---------------------------------------------------------------------------
NEW_FEATURES = {
    "high_fever": ("symptom", "Is your fever high - 39°C (102°F) or more?"),
    "fever_comes_and_goes": ("symptom", "Does your fever come and go in waves - shivering, then fever, then heavy sweating?"),
    "fever_over_a_week": ("symptom", "Have you had a fever for more than 7 days?"),
    "pain_behind_the_eyes": ("symptom", "Do you have pain behind your eyes, especially when you move them?"),
    "joint_pain": ("symptom", "Do you have pain in your joints (for example wrists, ankles, knees or fingers)?"),
    "joint_swelling": ("symptom", "Are any of your joints swollen?"),
    "bleeding_gums_or_nose": ("symptom", "Have you had bleeding from your gums or nose?"),
    "constipation": ("symptom", "Are you constipated?"),
    "dehydration_signs": ("symptom", "Do you have a very dry mouth, or are you passing much less urine than usual?"),
    "yellow_skin_or_eyes": ("symptom", "Have your skin or the whites of your eyes turned yellow?"),
    "burning_urination": ("symptom", "Does it burn or sting when you urinate (pee)?"),
    "frequent_urination": ("symptom", "Do you need to urinate much more often than usual?"),
    "urgent_urination": ("symptom", "Do you get sudden, urgent needs to urinate?"),
    "cloudy_or_smelly_urine": ("symptom", "Is your urine cloudy or unusually strong-smelling?"),
    "blood_in_urine": ("symptom", "Have you noticed blood in your urine (pink, red or brown)?"),
    "excessive_thirst": ("symptom", "Are you much thirstier than usual, even after drinking?"),
    "blurred_vision": ("symptom", "Has your vision become blurry?"),
    "slow_healing_wounds": ("symptom", "Do cuts or sores take much longer than usual to heal?"),
    "headache_one_side": ("symptom", "Is the headache mostly on one side of your head?"),
    "sensitivity_to_light": ("symptom", "Does light bother you or make the headache worse?"),
    "sensitivity_to_sound": ("symptom", "Do normal sounds bother you or make the headache worse?"),
    "visual_aura": ("symptom", "Before the headache, do you see flashing lights, zigzag lines or blind spots?"),
    "blister_rash": ("symptom", "Is the rash made of small itchy blisters that later crust over?"),
    "rash_spreads_from_face_down": ("symptom", "Did the rash start on your face or behind your ears and spread down your body?"),
    "white_spots_inside_cheeks": ("symptom", "Do you have tiny white spots on the inside of your cheeks?"),
    "lives_in_malaria_dengue_area": ("risk_factor", "Do you live in, or have you visited in the last month, an area with malaria or dengue (e.g. much of South Asia, Africa, South-East Asia or Latin America)?"),
    "recent_mosquito_bites": ("risk_factor", "Have you had a lot of mosquito bites recently?"),
    "unsafe_water_or_street_food": ("risk_factor", "In the last few weeks, have you drunk untreated water or eaten street food or food that may not have been prepared hygienically?"),
    "possibly_spoiled_food": ("risk_factor", "In the last 2 days, did you eat food that may have been spoiled or undercooked, or did people who ate with you also get sick?"),
    "contact_with_chickenpox_or_measles": ("risk_factor", "Have you been near someone with chickenpox or measles in the last 3 weeks?"),
    "family_history_of_diabetes": ("risk_factor", "Does a parent, brother or sister have diabetes?"),
}

# ---------------------------------------------------------------------------
# New conditions: knowledge base. Values = P(feature | condition).
# Unlisted symptoms: 0 (plus small noise). Unlisted risk factors: sampled at
# their DDXPlus population rate.
# ---------------------------------------------------------------------------
NEW_CONDITIONS = [
    {
        "name": "Dengue Fever", "icd10": "A90",
        "age": [(1, 14, 0.25), (15, 45, 0.55), (46, 80, 0.20)], "female": 0.5,
        "p": {"fever": 1.0, "high_fever": 0.85, "pain_head": 0.85, "pain_behind_the_eyes": 0.6,
              "muscle_pain": 0.75, "joint_pain": 0.65, "severe_pain": 0.45, "fatigue": 0.7, "chills": 0.4,
              "nausea": 0.5, "vomiting": 0.35, "decreased_appetite": 0.6, "skin_rash_or_lesion": 0.5,
              "itchy_rash": 0.2, "pain_abdomen": 0.2, "swollen_lymph_nodes": 0.15, "bleeding_gums_or_nose": 0.12,
              "unusual_bleeding_or_bruising": 0.1, "dehydration_signs": 0.15, "red_eyes": 0.1,
              "lives_in_malaria_dengue_area": 0.95, "recent_mosquito_bites": 0.65, "recent_travel_asia": 0.06,
              "recent_travel_latin_america": 0.04},
    },
    {
        "name": "Malaria", "icd10": "B54",
        "age": [(1, 14, 0.3), (15, 45, 0.5), (46, 80, 0.2)], "female": 0.48,
        "p": {"fever": 1.0, "high_fever": 0.7, "chills": 0.85, "fever_comes_and_goes": 0.45,
              "excessive_sweating": 0.7, "pain_head": 0.8, "muscle_pain": 0.6, "joint_pain": 0.25,
              "fatigue": 0.75, "nausea": 0.45, "vomiting": 0.35, "diarrhea": 0.15, "pain_abdomen": 0.2,
              "decreased_appetite": 0.5, "cough": 0.15, "pale_skin": 0.2, "yellow_skin_or_eyes": 0.07,
              "confusion": 0.03, "dehydration_signs": 0.1,
              "lives_in_malaria_dengue_area": 0.97, "recent_mosquito_bites": 0.6, "recent_travel_africa": 0.12,
              "recent_travel_asia": 0.03},
    },
    {
        "name": "Typhoid Fever", "icd10": "A01.0",
        "age": [(2, 14, 0.35), (15, 40, 0.5), (41, 75, 0.15)], "female": 0.48,
        "p": {"fever": 1.0, "fever_over_a_week": 0.6, "high_fever": 0.6, "pain_head": 0.75, "fatigue": 0.8,
              "pain_abdomen": 0.6, "pain_cramping": 0.15, "constipation": 0.35, "diarrhea": 0.3,
              "decreased_appetite": 0.7, "nausea": 0.3, "vomiting": 0.2, "cough": 0.3, "muscle_pain": 0.35,
              "chills": 0.35, "skin_rash_or_lesion": 0.1, "confusion": 0.05, "unintentional_weight_loss": 0.15,
              "unsafe_water_or_street_food": 0.8, "lives_in_malaria_dengue_area": 0.85,
              "contact_with_sick_person": 0.15, "recent_travel_asia": 0.05},
    },
    {
        "name": "Chikungunya", "icd10": "A92.0",
        "age": [(5, 14, 0.1), (15, 45, 0.45), (46, 85, 0.45)], "female": 0.55,
        "p": {"fever": 1.0, "high_fever": 0.7, "joint_pain": 0.95, "joint_swelling": 0.45, "severe_pain": 0.5,
              "pain_arm_or_shoulder": 0.45, "pain_leg_or_foot": 0.6, "pain_head": 0.55, "muscle_pain": 0.6,
              "fatigue": 0.7, "skin_rash_or_lesion": 0.45, "itchy_rash": 0.15, "nausea": 0.2,
              "pain_behind_the_eyes": 0.15, "chills": 0.3,
              "lives_in_malaria_dengue_area": 0.95, "recent_mosquito_bites": 0.65, "recent_travel_asia": 0.05,
              "recent_travel_latin_america": 0.05},
    },
    {
        "name": "Migraine", "icd10": "G43",
        "age": [(10, 17, 0.12), (18, 50, 0.73), (51, 75, 0.15)], "female": 0.75,
        "p": {"pain_head": 1.0, "headache_one_side": 0.6, "pain_throbbing": 0.8, "severe_pain": 0.6,
              "nausea": 0.7, "vomiting": 0.3, "sensitivity_to_light": 0.85, "sensitivity_to_sound": 0.75,
              "visual_aura": 0.3, "dizziness": 0.2, "symptoms_worse_with_exertion": 0.5, "fatigue": 0.3,
              "pain_eye": 0.15, "pain_neck": 0.2, "numbness_or_tingling": 0.08,
              "history_of_migraine": 0.6},
    },
    {
        "name": "Tension-Type Headache", "icd10": "G44.2",
        "age": [(12, 17, 0.08), (18, 55, 0.75), (56, 80, 0.17)], "female": 0.6,
        "p": {"pain_head": 1.0, "pain_pressure_or_heavy": 0.8, "pain_neck": 0.5, "headache_one_side": 0.1,
              "pain_throbbing": 0.1, "severe_pain": 0.08, "sensitivity_to_light": 0.15,
              "sensitivity_to_sound": 0.15, "nausea": 0.03, "fatigue": 0.35, "anxiety": 0.3,
              "pain_arm_or_shoulder": 0.15, "chronic_anxiety": 0.2},
    },
    {
        "name": "Urinary Tract Infection (UTI)", "icd10": "N39.0",
        "age": [(5, 15, 0.07), (16, 50, 0.6), (51, 85, 0.33)], "female": 0.85,
        "p": {"burning_urination": 0.85, "frequent_urination": 0.8, "urgent_urination": 0.75,
              "cloudy_or_smelly_urine": 0.45, "blood_in_urine": 0.25, "pain_groin_or_pelvis": 0.55,
              "pain_pressure_or_heavy": 0.25, "pain_cramping": 0.2, "pain_burning": 0.3, "pain_back": 0.08,
              "fever": 0.15, "chills": 0.06, "nausea": 0.1, "fatigue": 0.2},
    },
    {
        "name": "Gastroenteritis (Stomach Flu / Food Poisoning)", "icd10": "A09",
        "age": [(1, 14, 0.3), (15, 60, 0.55), (61, 90, 0.15)], "female": 0.5,
        "p": {"diarrhea": 0.9, "nausea": 0.75, "vomiting": 0.6, "pain_abdomen": 0.65, "pain_cramping": 0.6,
              "fever": 0.35, "high_fever": 0.05, "dehydration_signs": 0.35, "fatigue": 0.4,
              "decreased_appetite": 0.6, "muscle_pain": 0.15, "pain_head": 0.2, "chills": 0.15,
              "blood_in_stool": 0.03, "bloating": 0.2,
              "possibly_spoiled_food": 0.45, "contact_with_sick_person": 0.3, "unsafe_water_or_street_food": 0.3},
    },
    {
        "name": "Viral Hepatitis (Hepatitis A/E, Jaundice)", "icd10": "B15",
        "age": [(3, 14, 0.25), (15, 50, 0.6), (51, 80, 0.15)], "female": 0.45,
        "p": {"yellow_skin_or_eyes": 0.75, "pale_stools_dark_urine": 0.65, "fatigue": 0.85,
              "decreased_appetite": 0.8, "nausea": 0.7, "vomiting": 0.35, "pain_abdomen": 0.5, "fever": 0.5,
              "muscle_pain": 0.2, "joint_pain": 0.15, "diarrhea": 0.15, "general_malaise": 0.4,
              "unsafe_water_or_street_food": 0.65, "lives_in_malaria_dengue_area": 0.7,
              "contact_with_sick_person": 0.15},
    },
    {
        "name": "Possible Diabetes (needs a blood sugar test)", "icd10": "E11",
        "age": [(18, 39, 0.15), (40, 64, 0.55), (65, 90, 0.3)], "female": 0.47,
        "p": {"frequent_urination": 0.6, "excessive_thirst": 0.6, "fatigue": 0.55, "blurred_vision": 0.3,
              "slow_healing_wounds": 0.25, "unintentional_weight_loss": 0.25, "numbness_in_feet": 0.25,
              "numbness_or_tingling": 0.2, "decreased_appetite": 0.05,
              "overweight": 0.6, "family_history_of_diabetes": 0.45, "high_blood_pressure": 0.45,
              "high_cholesterol": 0.35, "diabetes": 0.0},
    },
    {
        "name": "Chickenpox", "icd10": "B01",
        "age": [(1, 14, 0.8), (15, 50, 0.2)], "female": 0.5,
        "p": {"skin_rash_or_lesion": 1.0, "blister_rash": 0.9, "itchy_rash": 0.9, "fever": 0.7, "fatigue": 0.5,
              "pain_head": 0.3, "decreased_appetite": 0.45, "sore_throat": 0.1, "swollen_lymph_nodes": 0.1,
              "general_malaise": 0.3,
              "contact_with_chickenpox_or_measles": 0.6, "attends_daycare": 0.3},
    },
    {
        "name": "Measles", "icd10": "B05",
        "age": [(1, 14, 0.7), (15, 35, 0.3)], "female": 0.5,
        "p": {"fever": 1.0, "high_fever": 0.8, "skin_rash_or_lesion": 0.95, "rash_spreads_from_face_down": 0.8,
              "cough": 0.85, "runny_nose_or_congestion": 0.8, "red_eyes": 0.75, "watery_eyes": 0.5,
              "white_spots_inside_cheeks": 0.5, "sore_throat": 0.3, "fatigue": 0.6, "decreased_appetite": 0.5,
              "diarrhea": 0.1, "swollen_lymph_nodes": 0.2, "sensitivity_to_light": 0.2,
              "contact_with_chickenpox_or_measles": 0.5, "vaccinations_up_to_date": 0.1},
    },
]

# Background rates of the NEW features in DDXPlus patients:
# default rate, and per-DDXPlus-condition overrides.
NEW_FEATURE_BACKGROUND = {
    "joint_pain": (0.03, {"Influenza": 0.35, "Acute HIV Infection": 0.3, "Lupus (SLE)": 0.6, "Sarcoidosis": 0.3,
                          "Ebola Virus Disease": 0.5, "Chagas Disease": 0.2,
                          "Upper Respiratory Infection (Common Cold)": 0.08}),
    "joint_swelling": (0.005, {"Lupus (SLE)": 0.3, "Sarcoidosis": 0.2}),
    "constipation": (0.04, {"Possible Pancreatic Tumor (Pancreatic Neoplasm)": 0.2, "Inguinal Hernia": 0.15}),
    "burning_urination": (0.008, {"Acute HIV Infection": 0.04}),
    "frequent_urination": (0.03, {}),
    "urgent_urination": (0.02, {}),
    "cloudy_or_smelly_urine": (0.008, {}),
    "blood_in_urine": (0.004, {}),
    "excessive_thirst": (0.02, {"Ebola Virus Disease": 0.1}),
    "blurred_vision": (0.02, {"Myasthenia Gravis": 0.3, "Cluster Headache": 0.1}),
    "slow_healing_wounds": (0.01, {}),
    "yellow_skin_or_eyes": (0.004, {"Possible Pancreatic Tumor (Pancreatic Neoplasm)": 0.5, "Anemia": 0.05,
                                    "Ebola Virus Disease": 0.05}),
    "sensitivity_to_light": (0.01, {"Cluster Headache": 0.4, "Influenza": 0.05}),
    "sensitivity_to_sound": (0.008, {"Cluster Headache": 0.2}),
    "visual_aura": (0.003, {}),
    "blister_rash": (0.002, {}),
    "rash_spreads_from_face_down": (0.001, {"Acute HIV Infection": 0.05}),
    "white_spots_inside_cheeks": (0.002, {}),
    "fever_comes_and_goes": (0.0, {}),       # conditional on fever, set below
    "fever_over_a_week": (0.0, {}),
    "high_fever": (0.0, {}),
    "headache_one_side": (0.0, {}),          # conditional on head pain
    "pain_behind_the_eyes": (0.0, {}),       # conditional on eye/head pain
    "bleeding_gums_or_nose": (0.005, {"Ebola Virus Disease": 0.4}),
    "dehydration_signs": (0.03, {"Ebola Virus Disease": 0.5, "Boerhaave Syndrome (Esophageal Rupture)": 0.2}),
    "lives_in_malaria_dengue_area": (0.2, {"Chagas Disease": 0.9, "Ebola Virus Disease": 0.95, "Tuberculosis": 0.4}),
    "recent_mosquito_bites": (0.12, {"Chagas Disease": 0.3}),
    "unsafe_water_or_street_food": (0.12, {"Ebola Virus Disease": 0.4}),
    "possibly_spoiled_food": (0.04, {"Scombroid Food Poisoning": 0.6}),
    "contact_with_chickenpox_or_measles": (0.02, {}),
    "family_history_of_diabetes": (0.2, {}),
}

PAIN_CHILD_PREFIX = "pain_"
RASH_CHILDREN = {"itchy_rash", "swollen_rash", "peeling_skin", "large_skin_lesion", "blister_rash",
                 "rash_spreads_from_face_down"}


def load_split(split):
    d = np.load(os.path.join(SRC, f"{split}.npz"))
    X = sparse.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=tuple(d["shape"]))
    return X, d["y"].astype(np.int16), d["age"], d["sex"], d["ddx"]


def enforce_hierarchy(X, idx, features):
    """Parent features are 1 whenever any child is 1 (matches DDXPlus)."""
    pain_children = [idx[f] for f in features if f.startswith(PAIN_CHILD_PREFIX)]
    X[:, idx["pain"]] |= X[:, pain_children].any(1)
    X[:, idx["skin_rash_or_lesion"]] |= X[:, [idx[f] for f in RASH_CHILDREN]].any(1)
    X[:, idx["swelling"]] |= X[:, [idx[f] for f in features if f.startswith("swelling_")]].any(1)
    X[:, idx["recent_travel_abroad"]] |= X[:, [idx[f] for f in features
                                              if f.startswith("recent_travel_") and f != "recent_travel_abroad"]].any(1)
    # pain behind the eyes is eye pain; headache_one_side is head pain
    X[:, idx["pain_eye"]] |= X[:, idx["pain_behind_the_eyes"]]
    X[:, idx["pain_head"]] |= X[:, idx["headache_one_side"]]
    X[:, idx["pain"]] |= X[:, idx["pain_eye"]] | X[:, idx["pain_head"]]
    # rash details only make sense with a rash; high/cyclic/long fever only with fever
    for f in ("high_fever", "fever_comes_and_goes", "fever_over_a_week"):
        X[:, idx["fever"]] |= X[:, idx[f]]


def impute_new_features(X_old, y, cond_names, features, idx, rng):
    """Add the new feature columns to DDXPlus patients with background rates."""
    n = X_old.shape[0]
    X = np.zeros((n, len(features)), dtype=bool)
    X[:, :X_old.shape[1]] = X_old.toarray().astype(bool)
    names = np.array(cond_names)[y]
    for f, (default, overrides) in NEW_FEATURE_BACKGROUND.items():
        p = np.full(n, default)
        for cname, val in overrides.items():
            p[names == cname] = val
        X[:, idx[f]] = rng.random(n) < p
    fever = X[:, idx["fever"]]
    hot = np.isin(names, ["Influenza", "Pneumonia", "Ebola Virus Disease", "Epiglottitis"])
    X[:, idx["high_fever"]] = fever & (rng.random(n) < np.where(hot, 0.6, 0.3))
    X[:, idx["fever_comes_and_goes"]] = fever & (rng.random(n) < 0.04)
    long_fever = np.select([names == "Tuberculosis", np.isin(names, ["Acute HIV Infection", "Lupus (SLE)",
                                                                     "Sarcoidosis"]), names == "Pneumonia"],
                           [0.6, 0.3, 0.15], 0.05)
    X[:, idx["fever_over_a_week"]] = fever & (rng.random(n) < long_fever)
    head = X[:, idx["pain_head"]]
    X[:, idx["headache_one_side"]] = head & (rng.random(n) < np.where(names == "Cluster Headache", 0.95,
                                                                       np.where(names == "Acute Sinusitis", 0.3, 0.12)))
    eye = X[:, idx["pain_eye"]]
    X[:, idx["pain_behind_the_eyes"]] = (eye & (rng.random(n) < np.where(names == "Cluster Headache", 0.7, 0.3))) | (
        head & ~eye & (rng.random(n) < np.where(names == "Influenza", 0.15, 0.03)))
    # Diabetic DDXPlus patients: more thirst / urination / slow healing.
    dia = X[:, idx["diabetes"]]
    for f, p in (("excessive_thirst", 0.15), ("frequent_urination", 0.2), ("slow_healing_wounds", 0.12),
                 ("family_history_of_diabetes", 0.5)):
        X[:, idx[f]] |= dia & (rng.random(n) < p)
    X[:, idx["yellow_skin_or_eyes"]] |= X[:, idx["liver_cirrhosis"]] & (rng.random(n) < 0.3)
    X[:, idx["visual_aura"]] |= X[:, idx["history_of_migraine"]] & (rng.random(n) < 0.15)
    X[:, idx["bleeding_gums_or_nose"]] |= X[:, idx["unusual_bleeding_or_bruising"]] & (rng.random(n) < 0.4)
    trip = X[:, [idx["recent_travel_africa"], idx["recent_travel_asia"], idx["recent_travel_latin_america"]]].any(1)
    X[:, idx["lives_in_malaria_dengue_area"]] |= trip & (rng.random(n) < 0.8)
    enforce_hierarchy(X, idx, features)
    return X


def sample_condition(cond, n, features, idx, meta, rf_rates, rng):
    X = np.zeros((n, len(features)), dtype=bool)
    p = cond["p"]
    for f, q in p.items():
        X[:, idx[f]] = rng.random(n) < q
    # Unlisted risk factors at population rate; unlisted symptoms: rare noise.
    for f in features:
        if f in p:
            continue
        if meta[f]["group"] == "risk_factor":
            X[:, idx[f]] = rng.random(n) < rf_rates.get(f, 0.0)
        else:
            X[:, idx[f]] = rng.random(n) < 0.003
    # The feature describing an existing diagnosis must not leak in for
    # "possible diabetes" patients (they don't know yet).
    if cond["name"].startswith("Possible Diabetes"):
        X[:, idx["diabetes"]] = False
    # Every patient needs at least one listed symptom.
    sym_cols = [idx[f] for f, q in p.items() if meta[f]["group"] == "symptom" and q > 0]
    empty = ~X[:, sym_cols].any(1)
    top = max((f for f in p if meta[f]["group"] == "symptom"), key=lambda f: p[f])
    X[empty, idx[top]] = True
    enforce_hierarchy(X, idx, features)

    bands = cond["age"]
    w = np.array([b[2] for b in bands]); w = w / w.sum()
    which = rng.choice(len(bands), n, p=w)
    age = np.array([rng.integers(bands[k][0], bands[k][1] + 1) for k in which], dtype=np.int16)
    sex = (rng.random(n) < cond["female"]).astype(np.int8)
    if "pregnant" in idx:  # only adult women can be pregnant
        X[:, idx["pregnant"]] &= (sex == 1) & (age >= 16) & (age <= 45)
    return X, age, sex


def main():
    rng = np.random.default_rng(SEED)
    # Keep the original 246-feature DDXPlus list next to the DDXPlus data.
    src_list = os.path.join(SRC, "symptoms_list.json")
    if not os.path.exists(src_list):
        shutil.copy(os.path.join(BASE, "datasets", "symptoms_list.json"), src_list)
    with open(src_list, encoding="utf-8") as f:
        old_features = json.load(f)
    assert len(old_features) == 246, "expected the original DDXPlus feature list"
    with open(os.path.join(SRC, "feature_metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(SRC, "conditions.json"), encoding="utf-8") as f:
        conditions = json.load(f)

    features = old_features + list(NEW_FEATURES)
    idx = {f: i for i, f in enumerate(features)}
    for f, (group, q) in NEW_FEATURES.items():
        meta[f] = {"group": group, "source": "CareBot extension (knowledge-based)", "question": q}
    for c in NEW_CONDITIONS:
        for f in c["p"]:
            assert f in idx, f"{c['name']}: unknown feature {f}"
    old_names = [c["name"] for c in conditions]
    all_conditions = conditions + [{"name": c["name"], "icd10": c["icd10"], "source": "CareBot extension"}
                                   for c in NEW_CONDITIONS]
    n_old, n_cls = len(conditions), len(all_conditions)

    # Population rates of risk factors from DDXPlus training patients.
    X_tr_old = load_split("train")[0]
    rates = np.asarray(X_tr_old.mean(0)).ravel()
    rf_rates = {f: float(rates[i]) for i, f in enumerate(old_features) if meta[f]["group"] == "risk_factor"}
    for f, (group, _) in NEW_FEATURES.items():
        if group == "risk_factor":
            rf_rates[f] = NEW_FEATURE_BACKGROUND[f][0]

    os.makedirs(OUT, exist_ok=True)
    for split, n_new in N_PER_SPLIT.items():
        X_old, y, age, sex, ddx = load_split(split)
        X = impute_new_features(X_old, y, old_names, features, idx, rng)
        parts_X, parts_y, parts_age, parts_sex = [X], [y], [age], [sex]
        for k, c in enumerate(NEW_CONDITIONS):
            Xc, a, s = sample_condition(c, n_new, features, idx, meta, rf_rates, rng)
            parts_X.append(Xc); parts_y.append(np.full(n_new, n_old + k, np.int16))
            parts_age.append(a); parts_sex.append(s)
        Xall = sparse.csr_matrix(np.vstack(parts_X).astype(np.uint8))
        yall = np.concatenate(parts_y)
        ddx_all = np.zeros((len(yall), n_cls), np.float16)
        ddx_all[:len(y), :n_old] = ddx
        ddx_all[np.arange(len(y), len(yall)), yall[len(y):]] = 1.0
        perm = rng.permutation(len(yall))
        Xall, yall, ddx_all = Xall[perm], yall[perm], ddx_all[perm]
        np.savez_compressed(os.path.join(OUT, f"{split}.npz"), data=Xall.data, indices=Xall.indices,
                            indptr=Xall.indptr, shape=np.array(Xall.shape), y=yall,
                            age=np.concatenate(parts_age)[perm], sex=np.concatenate(parts_sex)[perm], ddx=ddx_all)
        print(f"{split}: {len(yall):,} patients ({len(y):,} DDXPlus + {n_new * len(NEW_CONDITIONS):,} new), "
              f"avg {Xall.sum(1).mean():.1f} positive features", flush=True)

    with open(os.path.join(OUT, "conditions.json"), "w", encoding="utf-8") as f:
        json.dump(all_conditions, f, indent=1)
    with open(os.path.join(OUT, "feature_metadata.json"), "w", encoding="utf-8") as f:
        json.dump({k: meta[k] for k in features}, f, indent=1)
    for path in (os.path.join(OUT, "symptoms_list.json"), os.path.join(BASE, "datasets", "symptoms_list.json")):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(features, f, indent=2)
    print(f"{n_cls} conditions, {len(features)} features -> {os.path.relpath(OUT, BASE)}")


if __name__ == "__main__":
    main()
