"""
CareBot AI - DDXPlus dataset preparation

Converts the raw DDXPlus release (Fansi Tchango et al., NeurIPS 2022 Datasets
& Benchmarks, CC-BY 4.0, https://figshare.com/articles/dataset/DDXPlus_Dataset/20043374)
into the binary symptom-feature format CareBot's model, API and chatbot use.

Input  (download with --download, or place manually):
    datasets/ddxplus_raw/release_evidences.json
    datasets/ddxplus_raw/release_conditions.json
    datasets/ddxplus_raw/release_{train,validate,test}_patients.zip

Output:
    datasets/ddxplus_processed/{train,validate,test}.npz   sparse X + labels + age/sex
    datasets/symptoms_list.json                            ordered feature names
    datasets/ddxplus_processed/feature_metadata.json       feature -> source question / group
    datasets/ddxplus_processed/conditions.json             condition list + DDXPlus severity

DDXPlus evidences come in three types:
  B  binary          -> one feature each, with a readable snake_case name
  C  categorical     -> a few thresholded / grouped features (e.g. severe_pain)
  M  multi-choice    -> grouped by body region (165 pain locations -> ~12 regions)
"""
import argparse
import ast
import hashlib
import json
import os
import sys
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from scipy import sparse

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW = os.path.join(BASE, "datasets", "ddxplus_raw")
OUT = os.path.join(BASE, "datasets", "ddxplus_processed")

FIGSHARE_FILES = {
    "README.md": (40495496, "4f4cf9c153bb86157b53a2610bae9e00"),
    "release_evidences.json": (40495562, "7a179f8885b2c54677d934b35eaa9ba5"),
    "release_conditions.json": (62657140, "8bfa78b9bd3e1f8fba359fd663b0f637"),
    "release_test_patients.zip": (40495565, "6fd53d331cf19ed4439bf4f46b92ee94"),
    "release_validate_patients.zip": (40495571, "e4db88e9082f18410de6fd0cb7e74d18"),
    "release_train_patients.zip": (40495568, "f75a78420ccb061951daa4db2d62139b"),
}

# ---------------------------------------------------------------------------
# 1. Binary symptoms (is_antecedent = False)
# ---------------------------------------------------------------------------
BINARY_SYMPTOMS = {
    "E_91": "fever",
    "E_53": "pain",
    "E_159": "loss_of_consciousness",
    "E_129": "skin_rash_or_lesion",
    "E_154": "pale_skin",
    "E_155": "palpitations",
    "E_210": "vomiting_blood",
    "E_140": "black_stools",
    "E_51": "diarrhea",
    "E_75": "choking_sensation",
    "E_89": "fatigue",
    "E_114": "irritability",
    "E_82": "feeling_faint",
    "E_148": "nausea",
    "E_94": "chills",
    "E_220": "pain_worse_on_deep_breath",
    "E_161": "loss_of_appetite_or_early_fullness",
    "E_179": "blood_in_stool",
    "E_162": "unintentional_weight_loss",
    "E_173": "heartburn",
    "E_33": "pain_better_leaning_forward",
    "E_218": "symptoms_worse_with_exertion",
    "E_93": "numbness_in_feet",
    "E_66": "shortness_of_breath",
    "E_163": "vaginal_discharge",
    "E_30": "bloating",
    "E_127": "watery_eyes",
    "E_181": "runny_nose_or_congestion",
    "E_88": "severe_fatigue",
    "E_43": "seizure",
    "E_156": "facial_weakness_one_side",
    "E_144": "muscle_pain",
    "E_216": "pain_worse_with_movement",
    "E_201": "cough",
    "E_217": "symptoms_worse_lying_down",
    "E_215": "symptoms_worse_after_eating",
    "E_64": "breathless_on_minimal_effort",
    "E_96": "weight_gain",
    "E_50": "excessive_sweating",
    "E_97": "sore_throat",
    "E_9": "swollen_lymph_nodes",
    "E_76": "dizziness",
    "E_65": "difficulty_swallowing",
    "E_74": "red_eyes",
    "E_205": "jaw_pain_or_lockjaw",
    "E_63": "difficulty_speaking",
    "E_128": "brief_suffocation_episodes",
    "E_190": "excess_saliva",
    "E_39": "confusion",
    "E_212": "hoarse_voice",
    "E_206": "mouth_ulcers",
    "E_52": "double_vision",
    "E_203": "coughing_fits",
    "E_38": "jaw_weakness",
    "E_172": "drooping_eyelids",
    "E_84": "weakness_in_arms_or_legs",
    "E_90": "weakness_worse_with_fatigue",
    "E_211": "vomiting",
    "E_166": "vomiting_after_coughing",
    "E_112": "noisy_breathing_after_coughing",
    "E_178": "unusual_bleeding_or_bruising",
    "E_151": "swelling",
    "E_45": "coughing_blood",
    "E_194": "high_pitched_breathing",
    "E_83": "facial_or_eye_muscle_weakness",
    "E_157": "tingling_limbs_and_mouth",
    "E_176": "limb_or_face_paralysis",
    "E_42": "allergen_exposure",
    "E_214": "wheezing",
    "E_150": "able_to_pass_stool_or_gas",
    "E_32": "decreased_appetite",
    "E_221": "pain_worse_with_cough_or_straining",
    "E_202": "whooping_cough",
    "E_219": "symptoms_worse_at_night",
    "E_170": "itchy_eyes",
    "E_77": "coloured_sputum",
    "E_13": "symptoms_worsening_over_2_weeks",
    "E_14": "chest_pain_at_rest",
    "E_169": "itchy_nose_or_throat",
    "E_177": "numbness_or_tingling",
    "E_175": "general_malaise",
    "E_174": "weight_or_appetite_loss",
    "E_145": "heavy_menstrual_periods",
    "E_92": "sudden_red_cheeks",
    "E_192": "stiff_neck",
    "E_188": "pale_stools_dark_urine",
    "E_164": "irregular_heartbeat",
    "E_193": "muscle_spasms",
    "E_168": "tongue_protrusion",
    "E_180": "uncontrolled_eye_movement",
    "E_67": "waking_up_breathless",
    "E_171": "feeling_detached",
    "E_111": "fear_of_dying",
    "E_182": "green_or_yellow_nasal_discharge",
    "E_103": "loss_of_smell",
    "E_23": "pauses_in_breathing_during_sleep",
}

# ---------------------------------------------------------------------------
# 2. Antecedents / risk factors (is_antecedent = True)
# ---------------------------------------------------------------------------
BINARY_ANTECEDENTS = {
    "E_16": "anxiety",
    "E_102": "consulting_for_high_blood_pressure",
    "E_196": "surgery_in_last_month",
    "E_78": "heavy_alcohol_use",
    "E_146": "taking_anticoagulants",
    "E_105": "history_of_heart_attack_or_angina",
    "E_108": "poor_circulation",
    "E_104": "high_blood_pressure",
    "E_79": "smoker",
    "E_71": "high_cholesterol",
    "E_41": "contact_with_sick_person",
    "E_100": "taking_hormones",
    "E_69": "diabetes",
    "E_167": "pregnant",
    "E_115": "unprotected_sex_multiple_partners",
    "E_70": "overweight",
    "E_10": "taking_nsaids",
    "E_165": "family_history_of_pneumothorax",
    "E_8": "on_dialysis",
    "E_25": "family_history_of_cluster_headache",
    "E_184": "taking_vasodilators",
    "E_185": "history_of_head_trauma",
    "E_99": "history_of_migraine",
    "E_107": "history_of_stroke",
    "E_226": "prone_to_allergies",
    "E_62": "stimulant_drug_use",
    "E_49": "attends_daycare",
    "E_95": "parkinsons_disease",
    "E_37": "metastatic_cancer",
    "E_153": "osteoporosis_treatment",
    "E_124": "history_of_asthma",
    "E_98": "hiatal_hernia",
    "E_116": "recent_cold",
    "E_48": "lives_with_4_or_more_people",
    "E_2": "hiv_positive",
    "E_227": "immunosuppressed",
    "E_61": "intravenous_drug_use",
    "E_47": "inflammatory_bowel_disease",
    "E_27": "history_of_sti",
    "E_143": "exercises_regularly",
    "E_191": "former_smoker",
    "E_208": "underweight",
    "E_126": "liver_cirrhosis",
    "E_189": "partner_hiv_positive",
    "E_7": "poor_diet",
    "E_24": "history_of_anemia",
    "E_26": "family_history_of_anemia",
    "E_113": "chronic_kidney_failure",
    "E_160": "premature_birth",
    "E_28": "family_history_of_myasthenia_gravis",
    "E_20": "rheumatoid_arthritis",
    "E_80": "history_of_depression",
    "E_40": "contact_with_whooping_cough",
    "E_0": "recent_viral_infection",
    "E_1": "recent_antibiotics_for_ear_infection",
    "E_34": "active_cancer",
    "E_209": "vaccinations_up_to_date",
    "E_139": "heart_defect",
    "E_19": "hyperthyroidism",
    "E_31": "severe_copd",
    "E_22": "heart_valve_problem",
    "E_60": "energy_drinks",
    "E_35": "coffee_or_tea_drinker",
    "E_213": "recent_decongestants",
    "E_12": "severe_food_allergy",
    "E_44": "taking_corticosteroids",
    "E_4": "family_history_of_croup",
    "E_81": "chronic_anxiety",
    "E_109": "history_of_dvt",
    "E_110": "bedridden_recently",
    "E_17": "asian_descent",
    "E_18": "cystic_fibrosis",
    "E_118": "history_of_pneumonia",
    "E_123": "copd",
    "E_207": "lives_in_big_city",
    "E_86": "family_history_of_allergies",
    "E_87": "family_history_of_asthma",
    "E_141": "early_first_period",
    "E_11": "breastfed_over_9_months",
    "E_186": "sleep_apnea",
    "E_106": "heart_failure",
    "E_158": "endocrine_disorder",
    "E_187": "ate_dark_fish_or_swiss_cheese",
    "E_6": "chronic_pancreatitis",
    "E_125": "history_of_acid_reflux",
    "E_21": "history_of_pneumothorax",
    "E_222": "secondhand_smoke",
    "E_15": "recent_antipsychotics",
    "E_147": "recent_iv_im_sedation",
    "E_137": "lymph_nodes_removed",
    "E_149": "taking_calcium_channel_blockers",
    "E_197": "kidney_protein_loss",
    "E_3": "history_of_pericarditis",
    "E_29": "family_history_of_psychiatric_illness",
    "E_225": "family_history_of_early_heart_disease",
    "E_73": "ebola_contact",
    "E_138": "fibromyalgia",
    "E_101": "hospitalized_for_asthma",
    "E_46": "frequent_asthma_attacks",
    "E_119": "chronic_sinusitis",
    "E_72": "copd_flare_ups",
    "E_198": "works_in_agriculture",
    "E_200": "works_in_mining",
    "E_199": "works_in_construction",
    "E_121": "deviated_septum",
    "E_120": "nasal_polyps",
    "E_142": "mother_has_asthma",
    "E_195": "lives_in_suburbs",
    "E_183": "lives_in_rural_area",
    "E_224": "family_history_of_lung_cancer",
    "E_223": "family_history_of_pancreatic_cancer",
    "E_5": "history_of_fluid_in_lungs",
}

# ---------------------------------------------------------------------------
# 3. Body-region grouping for the multi-choice location evidences
#    (first matching rule wins, so more specific keywords come first)
# ---------------------------------------------------------------------------
REGION_RULES = [
    ("ear", ["ear", "tragus", "mastoid"]),
    ("eye", ["eye", "orbit"]),
    ("throat", ["tonsil", "pharynx", "thyroid cartilage", "palate", "palace", "uvula", "trachea",
                "larynx", "throat"]),
    ("mouth_or_jaw", ["teeth", "tooth", "mouth", "tongue", "jaw", "mandible", "commissure", "lip", "gum",
                      "vermilion"]),
    ("face_or_sinus", ["cheek", "nose", "sinus", "face", "chin", "temporomandibular"]),
    ("head", ["head", "forehead", "temple", "occiput", "scalp"]),
    ("neck", ["neck", "cervical", "nape", "clavicle", "trapezius"]),
    ("back", ["thoracic spine", "lumbar", "scapula", "back", "dorsal aspect of the trunk", "sacrum",
              "renal fossa"]),
    ("chest", ["chest", "breast", "sternum", "rib", "pectoral", "heart"]),
    ("abdomen", ["epigastri", "hypochondr", "flank", "iliac fossa", "abdomen", "belly", "umbilic",
                 "hypogastr", "stomach", "pubis", "suprapubic"]),
    ("groin_or_pelvis", ["groin", "iliac", "coccyx", "anus", "clitoris", "testic", "vagin", "labia",
                         "penis", "scrotum", "perine", "buttock", "pelvi", "hip", "pubic", "glans",
                         "hymen", "urethra", "vulva"]),
    ("arm_or_shoulder", ["shoulder", "biceps", "triceps", "forearm", "elbow", "wrist", "hand", "finger",
                         "thumb", "palm", "axilla", "arm", "deltoid"]),
    ("leg_or_foot", ["thigh", "ischio jambier", "knee", "popliteal", "calf", "ankle", "foot", "toe", "heel", "tibia",
                     "shin", "leg", "malleol", "sole", "plantar"]),
]

PAIN_CHARACTER = {  # E_54 value meaning (en) -> feature
    "burning": "pain_burning",
    "a knife stroke": "pain_sharp",
    "sharp": "pain_sharp",
    "heavy": "pain_pressure_or_heavy",
    "a cramp": "pain_cramping",
    "a pulse": "pain_throbbing",
    "tugging": "pain_pulling",
}
RADIATION_REGIONS = {"arm_or_shoulder", "mouth_or_jaw", "neck", "back"}
SWELLING_REGIONS = {"leg_or_foot": "swelling_legs_or_feet", "face_or_sinus": "swelling_face",
                    "mouth_or_jaw": "swelling_mouth_or_lips", "throat": "swelling_throat",
                    "neck": "swelling_neck"}
TRAVEL_GROUPS = {
    "North Africa": "recent_travel_africa", "West Africa": "recent_travel_africa",
    "South Africa": "recent_travel_africa", "Central America": "recent_travel_latin_america",
    "South America": "recent_travel_latin_america", "Asia": "recent_travel_asia",
    "South East Asia": "recent_travel_asia",
}


# User-facing names. DDXPlus uses clinical abbreviations (URTI, PSVT, SLE...)
# and one misspelling ("Larygospasm"); CareBot shows these names to patients.
DISPLAY_NAMES = {
    "Spontaneous pneumothorax": "Spontaneous Pneumothorax (Collapsed Lung)",
    "Cluster headache": "Cluster Headache",
    "Boerhaave": "Boerhaave Syndrome (Esophageal Rupture)",
    "Spontaneous rib fracture": "Spontaneous Rib Fracture",
    "GERD": "Acid Reflux (GERD)",
    "HIV (initial infection)": "Acute HIV Infection",
    "Anemia": "Anemia",
    "Viral pharyngitis": "Viral Pharyngitis (Sore Throat)",
    "Inguinal hernia": "Inguinal Hernia",
    "Myasthenia gravis": "Myasthenia Gravis",
    "Whooping cough": "Whooping Cough (Pertussis)",
    "Anaphylaxis": "Anaphylaxis (Severe Allergic Reaction)",
    "Epiglottitis": "Epiglottitis",
    "Guillain-Barre syndrome": "Guillain-Barre Syndrome",
    "Acute laryngitis": "Acute Laryngitis",
    "Croup": "Croup",
    "PSVT": "Supraventricular Tachycardia (PSVT)",
    "Atrial fibrillation": "Atrial Fibrillation",
    "Bronchiectasis": "Bronchiectasis",
    "Allergic sinusitis": "Allergic Rhinitis (Hay Fever)",
    "Chagas": "Chagas Disease",
    "Scombroid food poisoning": "Scombroid Food Poisoning",
    "Myocarditis": "Myocarditis",
    "Larygospasm": "Laryngospasm",
    "Acute dystonic reactions": "Acute Dystonic Reaction",
    "Localized edema": "Localized Edema (Swelling)",
    "SLE": "Lupus (SLE)",
    "Tuberculosis": "Tuberculosis",
    "Unstable angina": "Unstable Angina",
    "Stable angina": "Stable Angina",
    "Ebola": "Ebola Virus Disease",
    "Acute otitis media": "Middle Ear Infection (Otitis Media)",
    "Panic attack": "Panic Attack",
    "Bronchospasm / acute asthma exacerbation": "Asthma Attack (Bronchospasm)",
    "Bronchitis": "Bronchitis",
    "Acute COPD exacerbation / infection": "COPD Flare-up",
    "Pulmonary embolism": "Pulmonary Embolism",
    "URTI": "Upper Respiratory Infection (Common Cold)",
    "Influenza": "Influenza",
    "Pneumonia": "Pneumonia",
    "Acute rhinosinusitis": "Acute Sinusitis",
    "Chronic rhinosinusitis": "Chronic Sinusitis",
    "Bronchiolitis": "Bronchiolitis",
    "Pulmonary neoplasm": "Possible Lung Tumor (Pulmonary Neoplasm)",
    "Possible NSTEMI / STEMI": "Possible Heart Attack (NSTEMI / STEMI)",
    "Sarcoidosis": "Sarcoidosis",
    "Pancreatic neoplasm": "Possible Pancreatic Tumor (Pancreatic Neoplasm)",
    "Acute pulmonary edema": "Acute Pulmonary Edema",
    "Pericarditis": "Pericarditis",
}


def display_name(eng_name: str) -> str:
    if eng_name.startswith("Guillain"):  # the release has a mis-encoded accent here
        return DISPLAY_NAMES["Guillain-Barre syndrome"]
    if eng_name not in DISPLAY_NAMES:
        sys.exit(f"No display name for condition {eng_name!r}; add it to DISPLAY_NAMES.")
    return DISPLAY_NAMES[eng_name]


def region_of(location: str):
    loc = location.lower()
    for region, keywords in REGION_RULES:
        if any(k in loc for k in keywords):
            return region
    return None


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download():
    os.makedirs(RAW, exist_ok=True)
    for name, (file_id, checksum) in FIGSHARE_FILES.items():
        path = os.path.join(RAW, name)
        if os.path.exists(path) and md5(path) == checksum:
            print(f"  ok        {name}")
            continue
        print(f"  download  {name} ...")
        urllib.request.urlretrieve(f"https://ndownloader.figshare.com/files/{file_id}", path)
        if md5(path) != checksum:
            sys.exit(f"Checksum mismatch for {name}; delete it and retry.")


class FeatureBuilder:
    """Maps one DDXPlus evidence list to a set of CareBot feature names."""

    def __init__(self, evidences: dict):
        self.ev = evidences
        missing = [k for k, v in evidences.items() if v["data_type"] == "B"
                   and k not in BINARY_SYMPTOMS and k not in BINARY_ANTECEDENTS]
        if missing:
            sys.exit(f"Unmapped binary evidences: {missing}")

        def meaning(code, value):
            return evidences[code]["value_meaning"].get(value, {}).get("en", value)

        self.location_region = {}
        unmapped = set()
        for code in ("E_55", "E_57", "E_152", "E_133"):
            for value in evidences[code]["possible-values"]:
                name = meaning(code, value)
                if name == "nowhere":
                    continue
                region = region_of(name)
                if region is None:
                    unmapped.add(name)
                self.location_region[(code, value)] = region
        if unmapped:
            print(f"  note: {len(unmapped)} rare locations not grouped: {sorted(unmapped)}")
        self.meaning = meaning

        regions = [r for r, _ in REGION_RULES]
        self.features = (
            list(dict.fromkeys(BINARY_SYMPTOMS.values()))
            + [f"pain_{r}" for r in regions]
            + [f"pain_radiates_to_{r}" for r in regions if r in RADIATION_REGIONS]
            + sorted(set(PAIN_CHARACTER.values()))
            + ["severe_pain", "sudden_onset_pain", "itchy_rash", "swollen_rash", "peeling_skin",
               "large_skin_lesion"]
            + sorted(set(SWELLING_REGIONS.values()))
            + ["recent_travel_abroad"] + sorted(set(TRAVEL_GROUPS.values()))
            + list(BINARY_ANTECEDENTS.values())
        )
        assert len(self.features) == len(set(self.features)), "duplicate feature names"
        self.index = {f: i for i, f in enumerate(self.features)}

    def encode(self, evidence_list):
        out = set()
        for item in evidence_list:
            if "_@_" not in item:
                out.add(BINARY_SYMPTOMS.get(item) or BINARY_ANTECEDENTS[item])
                continue
            code, value = item.split("_@_")
            if code == "E_55":
                region = self.location_region.get((code, value))
                if region:
                    out.add(f"pain_{region}")
            elif code == "E_57":
                region = self.location_region.get((code, value))
                if region in RADIATION_REGIONS:
                    out.add(f"pain_radiates_to_{region}")
            elif code == "E_152":
                region = self.location_region.get((code, value))
                if region in SWELLING_REGIONS:
                    out.add(SWELLING_REGIONS[region])
            elif code == "E_54":
                feat = PAIN_CHARACTER.get(self.meaning(code, value))
                if feat:
                    out.add(feat)
            elif code == "E_56" and int(value) >= 7:
                out.add("severe_pain")
            elif code == "E_59" and int(value) >= 7:
                out.add("sudden_onset_pain")
            elif code == "E_136" and int(value) >= 4:
                out.add("itchy_rash")
            elif code == "E_132" and int(value) >= 4:
                out.add("swollen_rash")
            elif code == "E_131" and self.meaning(code, value) == "Y":
                out.add("peeling_skin")
            elif code == "E_135" and self.meaning(code, value) == "Y":
                out.add("large_skin_lesion")
            elif code == "E_204" and value != "V_10":
                out.add("recent_travel_abroad")
                group = TRAVEL_GROUPS.get(self.meaning(code, value))
                if group:
                    out.add(group)
            # E_58 (how precisely located), E_130 (rash colour), E_133 (rash
            # location) and E_134 (rash pain) are dropped: too fine-grained for
            # a symptom picker and they add little signal on top of the above.
        return out


def process_split(split, builder, cond_index):
    with zipfile.ZipFile(os.path.join(RAW, f"release_{split}_patients.zip")) as z:
        df = pd.read_csv(z.open(z.namelist()[0]),
                         usecols=["AGE", "SEX", "PATHOLOGY", "EVIDENCES", "DIFFERENTIAL_DIAGNOSIS"])

    # Differential diagnosis -> (n_patients x n_conditions) probability matrix,
    # used as a soft training target by the deep model.
    n_cond = len(set(cond_index.values()))
    ddx = np.zeros((len(df), n_cond), dtype=np.float16)
    for r, dd_str in enumerate(df["DIFFERENTIAL_DIAGNOSIS"].values):
        for name, prob in ast.literal_eval(dd_str):
            ddx[r, cond_index[name]] = prob
    sums = ddx.astype(np.float32).sum(axis=1, keepdims=True)
    ddx = (ddx / np.where(sums > 0, sums, 1)).astype(np.float16)

    rows, cols = [], []
    for r, ev_str in enumerate(df["EVIDENCES"].values):
        for feat in builder.encode(json.loads(ev_str.replace("'", '"'))):
            rows.append(r)
            cols.append(builder.index[feat])
    X = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.uint8), (np.array(rows), np.array(cols))),
        shape=(len(df), len(builder.features)),
    )
    X.data[:] = 1  # guard against accidental duplicate (row, col) pairs summing
    y = df["PATHOLOGY"].map(cond_index)
    if y.isna().any():
        sys.exit(f"Unknown pathologies in {split}: {df.loc[y.isna(), 'PATHOLOGY'].unique()}")

    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(
        os.path.join(OUT, f"{split}.npz"),
        data=X.data, indices=X.indices, indptr=X.indptr, shape=X.shape,
        y=y.values.astype(np.int16), age=df["AGE"].values.astype(np.int16),
        sex=(df["SEX"].values == "F").astype(np.int8),
        ddx=ddx,
    )
    print(f"  {split:9s} {X.shape[0]:>9,} patients, {X.nnz / X.shape[0]:.1f} features/patient")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true", help="download the raw DDXPlus files first")
    args = parser.parse_args()

    if args.download:
        print("Downloading DDXPlus from figshare...")
        download()

    with open(os.path.join(RAW, "release_evidences.json"), encoding="utf-8") as f:
        evidences = json.load(f)
    with open(os.path.join(RAW, "release_conditions.json"), encoding="utf-8") as f:
        conditions = json.load(f)

    cond_keys = sorted(conditions, key=lambda k: display_name(conditions[k]["cond-name-eng"]))
    # Patient files use the English name in the English release and the French
    # condition_name in the French one; accept either.
    cond_index = {}
    for i, k in enumerate(cond_keys):
        cond_index[k] = i
        cond_index[conditions[k]["cond-name-eng"]] = i
    builder = FeatureBuilder(evidences)
    print(f"Building {len(builder.features)} features for {len(cond_keys)} conditions")

    for split in ("train", "validate", "test"):
        process_split(split, builder, cond_index)

    with open(os.path.join(BASE, "datasets", "symptoms_list.json"), "w", encoding="utf-8") as f:
        json.dump(builder.features, f, indent=2)
    with open(os.path.join(OUT, "conditions.json"), "w", encoding="utf-8") as f:
        json.dump([{"name": display_name(conditions[k]["cond-name-eng"]),
                    "ddxplus_name": conditions[k]["cond-name-eng"], "icd10": conditions[k]["icd10-id"],
                    "ddxplus_severity": conditions[k]["severity"]} for k in cond_keys], f, indent=2)

    meta = {}
    for code, name in {**BINARY_SYMPTOMS, **BINARY_ANTECEDENTS}.items():
        meta[name] = {"group": "risk_factor" if code in BINARY_ANTECEDENTS else "symptom",
                      "source": code, "question": evidences[code]["question_en"]}
    for name in builder.features:
        meta.setdefault(name, {"group": "risk_factor" if name.startswith("recent_travel") else "symptom",
                               "source": "derived from DDXPlus categorical/multi-choice evidence"})
    with open(os.path.join(OUT, "feature_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"Wrote datasets/symptoms_list.json and {os.path.relpath(OUT, BASE)}/")


if __name__ == "__main__":
    main()
