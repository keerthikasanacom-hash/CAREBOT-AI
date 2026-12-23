# 🏥 CareBot AI — Complete Project Documentation

**An educational, full-stack AI healthcare assistant.** It combines a deep
learning symptom model, an adaptive question-asking chatbot, a skin-image CNN
and a real-data hospital locator to give *preliminary* health guidance.

> ⚠️ **CareBot AI is NOT medical software.** It is an educational and
> portfolio project. Every prediction, risk level and recommendation is
> AI-generated and is **not a medical diagnosis**. Never use it for real
> medical decisions. Always consult a licensed healthcare professional.

---

## Table of Contents
1. [System Overview](#1-system-overview)
2. [Architecture](#2-architecture)
3. [Technology Stack: What & Why](#3-technology-stack-what--why)
4. [The Datasets](#4-the-datasets)
5. [Module 1: Disease Prediction (Deep MLP)](#5-module-1-disease-prediction-deep-mlp)
6. [Module 2: AI Chatbot (Adaptive Questioning)](#6-module-2-ai-chatbot-adaptive-questioning)
7. [Module 3: Skin Image Detection (CNN)](#7-module-3-skin-image-detection-cnn)
8. [Module 4: Guidance, Risk & Hospitals](#8-module-4-guidance-risk--hospitals)
9. [Supporting Modules](#9-supporting-modules-auth-dashboard-reports)
10. [Why These Choices Over Alternatives](#10-why-these-choices-over-alternatives-summary)
11. [Limitations & Honesty](#11-limitations--honesty)
12. [How to Run & Retrain](#12-how-to-run--retrain)

---

## 1. System Overview

CareBot AI is a **client–server web application**:

- A **React single-page app** (the user interface).
- A **FastAPI backend** (REST API, auth, business logic).
- **Trained models**: a residual MLP for symptoms and a ConvNeXt CNN for skin
  photos. Both were trained offline in PyTorch and run in the API without
  PyTorch.
- A **SQLite/PostgreSQL database** for users, history, chat sessions,
  reports and uploads.

| Module | Technique | Status |
|---|---|---|
| Disease prediction | Residual MLP (PyTorch → NumPy), 61 conditions, 277 features, optional age/sex | ✅ Working |
| AI chatbot | Symptom extraction + information-gain yes/no questions | ✅ Working, offline, no API key |
| Image detection | ConvNeXt-Tiny CNN on SCIN phone photos (ONNX) | ✅ Working (8 classes, modest accuracy) |
| "Doesn't fit" check | Symptom likelihoods per condition | ✅ Working |
| Guidance / recommendations | Curated knowledge base (`disease_info.json`) | ✅ Working |
| Risk assessment | Severity rules + emergency escalation | ✅ Working |
| Hospital locator | OpenStreetMap / Nominatim, specialty-ranked | ✅ Real facilities, no API key |
| Auth / Dashboard / Reports | JWT + SQLAlchemy + Recharts | ✅ Working |

---

## 2. Architecture

```
┌──────────────────────────┐        HTTPS/JSON         ┌───────────────────────────┐
│  Frontend (React + Vite) │  ───────────────────────▶ │  Backend (FastAPI)        │
│  Tailwind, Router, Axios │  ◀─────────────────────── │  Routers → Services       │
└──────────────────────────┘        JWT bearer         └────────────┬──────────────┘
                                                                    │
       ┌──────────────────┬──────────────────┬──────────────────────┼─────────────────────┐
       ▼                  ▼                  ▼                      ▼                     ▼
 ml_service.py     chatbot_service.py  inquiry_service.py    image_service.py    hospital_service.py
 (deep MLP,        (extraction,        (posterior +          (ConvNeXt ONNX +    (Nominatim search,
  risk, fit check)  conversation)       info-gain questions)  quality checks)     specialty ranking)
       │                                     │                      │                     │
       ▼                                     ▼                      ▼                     ▼
 models/disease_mlp.*              models/symptom_likelihoods  models/image_model/   OpenStreetMap
 datasets/disease_info.json        .npz                        skin_cnn.onnx         (cached 1 h)

                       SQLite / PostgreSQL (SQLAlchemy ORM): 6 tables
```

**Design pattern:** thin **routers** (the HTTP layer) delegate to
**services** (the business logic), which load **artifacts** (trained models
and the JSON knowledge base) once per process. Each piece can be tested or
replaced on its own. For example, the image service rejects unsuitable
images and reports a service error when the CNN is missing.

---

## 3. Technology Stack: What & Why

### 3.1 Frontend

| Technology | Role | Why this, not the alternative |
|---|---|---|
| **React 18** | UI library | Its component model fits a multi-page app with reusable cards (guidance, hospitals, risk). Chosen over **Angular** (heavier) and **vanilla JS** (hard to maintain at this size). |
| **Vite 5** | Build tool / dev server | Near-instant hot reload. Chosen over **Create React App** (deprecated) and **Next.js** (it adds server rendering a pure SPA doesn't need). |
| **Tailwind CSS** | Styling | Utility classes give a consistent design quickly. Chosen over **Bootstrap** (generic look). |
| **React Router** | Client-side routing | The standard for SPA navigation. |
| **Axios** | HTTP client | Interceptors attach the JWT and handle a 401 by logging out, all in one place. |
| **Recharts** | Dashboard charts | Declarative React charts. |
| **Framer Motion** | Animations | Simple transitions. |
| **Lucide Icons** | Icons | Lightweight, tree-shakeable SVG icons. |

### 3.2 Backend

| Technology | Role | Why this, not the alternative |
|---|---|---|
| **FastAPI** | Web framework | Async, with **automatic OpenAPI docs** at `/docs` and built-in Pydantic validation. Chosen over **Flask** (no built-in validation or docs) and **Django** (too heavy for a JSON API). |
| **Uvicorn** | ASGI server | Runs the FastAPI app. |
| **Pydantic** | Request/response schemas | Enforces the API contract. |
| **SQLAlchemy** | ORM | The same code runs on **SQLite in dev and PostgreSQL in prod**. |
| **python-jose** | JWT tokens | Stateless auth. |
| **passlib + bcrypt** | Password hashing | Slow, salted, industry-standard hashing. |

### 3.3 Machine Learning & Data

| Technology | Role | Why |
|---|---|---|
| **PyTorch + torchvision** (training only) | Trains the disease MLP and fine-tunes the skin CNN | The standard deep learning toolkit, with pretrained CNN backbones. It is **not** needed at runtime. |
| **NumPy** | Runs the MLP forward pass in the API | Removes PyTorch from the backend image. The forward pass mirrors the training model exactly. |
| **ONNX + onnxruntime** | Runs the skin CNN in the API | A portable, fast CPU inference format that needs no PyTorch or TensorFlow. |
| **scikit-learn** | Fallback logistic-regression model and baseline | Used to train the fallback model and to compare against the MLP. |
| **pandas / joblib** | Data handling and model files | |
| **Pillow** | Image decoding, EXIF orientation, resize/crop | |

### 3.4 Database & Infrastructure

| Technology | Role | Why |
|---|---|---|
| **SQLite** | Dev database | Needs no setup. |
| **PostgreSQL** | Prod database (optional) | Switching only means changing `DATABASE_URL`. |
| **Docker + docker-compose** | Containers | Reproducible deployment of both services. |
| **OpenStreetMap Nominatim** | Hospital data | Real facilities with no API key or billing. |

---

## 4. The Datasets

### 4.1 DDXPlus (symptom model)

[DDXPlus](https://figshare.com/articles/dataset/DDXPlus_Dataset/20043374)
(Fansi Tchango et al., NeurIPS 2022 Datasets & Benchmarks, CC-BY 4.0) has
about **1.3 million synthetic patients**. They were generated from a medical
knowledge base covering **49 conditions**, mostly respiratory, cardiac and
emergency, and the dataset comes with official train, validate and test
splits.

`scripts/prepare_ddxplus.py` converts the 223 coded DDXPlus evidences into
readable binary features. For example, `E_91` becomes `fever`, and 165 pain
locations collapse into body regions. It also gives each condition a
patient-friendly name.

### 4.2 CareBot extension (+12 conditions)

DDXPlus has no dengue, malaria, typhoid, migraine, UTI or gastroenteritis,
and no open dataset of real patients exists for them.
`scripts/build_extended_dataset.py` follows the **same method DDXPlus used**.
It starts from a knowledge base of how often each symptom occurs in each
condition, then samples synthetic patients from it (about 20k per new
condition).

- **Added conditions:** Dengue Fever, Malaria, Typhoid Fever, Chikungunya,
  Migraine, Tension-Type Headache, UTI, Gastroenteritis, Viral Hepatitis,
  Possible Diabetes, Chickenpox and Measles.
- **New features** include `pain_behind_the_eyes`, `burning_urination` and
  `lives_in_malaria_dengue_area`. Each gets a plausible background rate in
  DDXPlus patients, so the model doesn't learn that a feature appears *only*
  in the new conditions.
- The frequencies are **hand-authored estimates** from WHO, CDC and NHS
  descriptions and textbooks. They are not measured from patient records.

**Result** (`datasets/carebot_processed/`): **61 conditions**, **277
features**, 1,265,602 training patients and 165,729 test patients.

### 4.3 Knowledge base (`datasets/disease_info.json`)

For each of the 61 conditions it holds:
- a description and typical course
- **urgency**: `emergency` 11, `urgent` 12, `soon` 23, `self_care` 15
- do-now steps, home remedies, things to avoid, when to see a doctor and
  emergency signs
- **specialty** (17 different specialties)
- **severity**: Low 16, Medium 28, High 17
- an ICD-10 code

### 4.4 Skin images

- **SCIN** (Google Research, 2024): smartphone photos contributed by US
  internet users and labelled by up to 3 dermatologists.
  `scripts/prepare_scin.py` keeps cases whose top label has weight ≥ 0.5, maps
  them to CareBot's classes, and splits **by case** into 70 / 15 / 15.
- **Fitzpatrick17k**: clinical atlas photos, added to the **training set
  only** (635 images). `scripts/prepare_fitzpatrick.py` covers this step.
  The images are downloaded for local training only and are never
  redistributed. Their annotations are CC BY-NC-SA.
- **Split sizes:** 4,459 training images, 695 validation and 691 test.

### 4.5 Legacy data

The first version used a programmatically generated dataset (40 diseases, 134
symptoms, 6,000 rows) and a RandomForest. It has been removed from the
project, but it is still in git history (commit `1c62290`).

---

## 5. Module 1: Disease Prediction (Deep MLP)

### 5.1 The problem
Given a few symptoms (plus optional age and sex), rank **61 conditions** by
probability. The input is 277 binary features, so this is multi-class
classification on sparse tabular data. Real users enter **2–5 symptoms**, not
a full clinical record, and the whole design follows from that.

### 5.2 The model: residual MLP (`scripts/train_deep_model.py`)

```
input: 277 features + 10 demographic inputs
  → Linear(287 → 512)
  → 3 × residual block [LayerNorm → Linear(512→1024) → GELU → Linear(1024→512)] + skip
  → LayerNorm → Linear(512 → 61) → softmax / temperature
```
It has 3.33 M parameters. Training ran for 15 epochs with dropout 0.15,
batch size 2048 and a learning rate of 2e-3.

Key training ideas:
- **Dynamic partial-symptom augmentation.** In every epoch, each patient is
  shown with a *new* random subset of 1–8 symptoms and a random share of risk
  factors. 25% of rows stay complete. A model trained only on complete
  records scores about 99% on complete records but only about 66% on short
  lists.
- **Optional age and sex.** Each has a "known" flag and is randomly hidden
  during training, so the model works with or without them.
- **Temperature calibration** on the validation set (T ≈ 1.10), so the
  percentages shown to users are honest.
- **Served without PyTorch.** The weights are exported to
  `models/disease_mlp.npz`, and `ml_service.py` re-implements the forward pass
  in NumPy.

**Fallback:** if the MLP files are missing, the API loads the multinomial
logistic regression from `scripts/train_model.py`
(`models/disease_model.joblib`). It was trained with fixed sparse copies of
each patient.

### 5.3 Evaluation (official held-out test set, 165,729 patients)

| Input given to the model | MLP top-1 | MLP top-3 | LogReg top-1 | LogReg top-3 |
|---|---|---|---|---|
| 2–5 symptoms, no risk factors (typical use) | **78.8%** | **93.8%** | 78.1% | 93.4% |
| 2–5 symptoms + age & sex | **79.8%** | **94.3%** | 78.5% | 93.5% |
| 3–6 symptoms + some risk factors | 93.8% | 99.3% | 93.7% | 99.3% |
| Complete patient record | 99.4% | 99.99% | 99.3% | 99.99% |

The MLP's calibration error (ECE) is 0.005 on typical inputs, against 0.010
for logistic regression. The weakest conditions on short inputs (F1) are
Acute Sinusitis, Heart Attack, Dengue, Unstable Angina, Typhoid and Stable
Angina. These conditions share many symptoms with their neighbours.

> **Caveat:** all of these numbers are measured on **simulated** patients.
> They show the model learned the patterns in the data. They are **not** a
> clinical accuracy claim.

### 5.4 The "doesn't fit" warning
A classifier always picks one of its known conditions. `ml_service.fit_warning()`
checks each reported symptom against `P(symptom | condition)` for the top-3
conditions. A symptom counts as unexplained when it appears in fewer than 3%
of patients with *any* of them. If at least a third of the user's symptoms are
unexplained, the response includes `fit_warning`: "your illness may be
something CareBot doesn't know". The thresholds were tuned for a low
false-alarm rate. `scripts/evaluate_fit_check.py` measured it on 3,000 test
patients with 2–5 symptoms each:

| Measurement | Result |
|---|---|
| False alarms (the condition is one the model knows) | **1.0%** |
| Detection (the true condition is hidden from the model) | **17.1%** |

The warning is a cautious hint, not a reliable "unknown illness" detector.

---

## 6. Module 2: AI Chatbot (Adaptive Questioning)

### 6.1 What it does
The user describes symptoms in plain English, for example "I have a fever and
a headache but no cough". CareBot then asks **short yes/no questions**, each
chosen to be the most informative one at that point, and finishes with the
top 3 conditions and structured guidance.

### 6.2 How it works
1. **Extraction** (`chatbot_service.py`):
   - A synonym dictionary maps everyday phrases to feature IDs ("throwing up"
     becomes `vomiting`). Every feature name is also matched directly.
   - Matching is whole-word, so "rash" doesn't match inside "crash".
   - **Clause-aware negation:** "fever but no cough" records `fever` as present
     and `cough` as **denied**. Denied symptoms are kept as evidence, not
     dropped.
2. **Probability** (`inquiry_service.posterior`):
   `P(d) ∝ MLP(d | positives, age, sex) × Π_denied (1 − P(f | d))`. The
   frequencies come from `models/symptom_likelihoods.npz` and are clipped to
   [0.08, 0.92], so one wrong answer can't rule a condition out.
3. **Next question** (`best_question`): the yes/no question with the
   **largest expected information gain**, meaning the biggest expected drop in
   entropy over the 61 conditions. Pain questions use readable custom
   wording.
4. **Stopping** (`should_stop`): the chatbot asks at least 3 questions. It
   stops when the top condition reaches 90%, an emergency condition reaches
   50%, the information gain drops below 0.01 bits, or after 8 questions.
5. **Safety:**
   - An un-negated emergency phrase ("crushing chest pain", "can't breathe")
     triggers an immediate "call emergency services" reply.
   - The answer parser understands yes / no / not sure / "show results now".
   - "No, but my head hurts" in reply to "pain anywhere?" counts as a yes.
6. **State** (confirmed, denied and unsure symptoms, questions asked, the
   pending question) is saved in the `chat_sessions` table. Each conversation
   writes one history entry.

### 6.3 Evaluation (`scripts/evaluate_chatbot.py`, 1,000 held-out test patients)
Each simulated patient opens with **one** real symptom and then answers
truthfully from their record:

| Strategy | Top-1 | Top-3 | Avg questions |
|---|---|---|---|
| Opening symptom only | 28.8% | 51.5% | 0 |
| Random sensible questions | 39.1% | 63.2% | 8 |
| **Information gain (CareBot)** | **85.9%** | **95.8%** | **4.5** |

### 6.4 Why not a Large Language Model?

| Reason | Explanation |
|---|---|
| **No API key, no cost** | Runs fully offline. |
| **Deterministic and auditable** | Every question traces back to a probability, and it can't invent conditions or advice. |
| **Privacy** | No health text leaves the server. |
| **Measurable** | The questioning policy can be evaluated in simulation, as in §6.3. |

An LLM could later replace **only the free-text extraction step** and keep the
questioning engine. `.env.example` has `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`
placeholders for this, but nothing uses them yet.

---

## 7. Module 3: Skin Image Detection (CNN)

### 7.1 What it does
The user uploads a skin photo. CareBot returns the **top 3 of 8 classes** with
confidences, a recommendation, and a warning when the photo is unusable or
the model is unsure.

**Classes:** Acne / Folliculitis, Eczema / Dermatitis, Fungal Infection
(Tinea), Herpes (Cold Sores / Shingles), Insect Bite, Psoriasis, Urticaria
(Hives) and Other Skin Condition. Look-alike conditions were merged to make
the classes learnable.

### 7.2 Training (`scripts/train_image_model.py`)
1. **Choosing a backbone.** Frozen-feature probes compared EfficientNet-B0,
   ResNet-50 and ConvNeXt-Tiny, and **ConvNeXt-Tiny** (ImageNet-pretrained)
   was selected.
2. **Fine-tuning.** Full fine-tuning used skin-appropriate augmentation, 12
   epochs and early stopping, with SCIN and Fitzpatrick17k training images.
3. **Calibration and export.** The model was temperature-calibrated (T ≈ 1.31)
   and exported to `models/image_model/skin_cnn.onnx` plus `config.json`.

### 7.3 Inference (`image_service.py`)
- The service fixes EXIF orientation, resizes the shorter side to 256 px,
  center-crops to 224 px and applies ImageNet normalisation.
- **Test-time augmentation:** it averages the logits of the original and
  mirrored image.
- **Quality checks:** it rejects a photo that fails experimental quality
  checks or has top-1 confidence below 35% (HTTP 422).
- **Unavailable model:** if the ONNX model is missing or fails, the API
  returns HTTP 503 instead of substituting a heuristic assessment.

### 7.4 Evaluation (SCIN test set)

| Level | Top-1 | Top-3 | Balanced accuracy |
|---|---|---|---|
| Per image (691) | 41.5% | 81.5% | 34.5% |
| Per case (photos of one case combined) | **45.7%** | **84.8%** | 38.1% |

Recall is best for Eczema / Dermatitis (65%) and weakest for Insect Bite (15%)
and Tinea (21%). Phone photos of skin are genuinely hard, since conditions
look alike and vary with skin tone and lighting. Top-3 is the useful number
here, and the UI says plainly that this is not a diagnosis.

---

## 8. Module 4: Guidance, Risk & Hospitals

### 8.1 Guidance
The guidance is **curated content**, not generated text. Each top-3 condition
gets a `ConditionDetail` with urgency, typical course, do-now steps, home
remedies, things to avoid, when to see a doctor and emergency signs. The
frontend shows them in `ConditionGuidance.jsx`, with one tab per condition and
an urgency banner.

### 8.2 Risk assessment (`ml_service._risk_level`)
Risk starts from the **top condition's severity**. It is raised to **High** if
*any* High-severity condition in the top 3 is at least **25%** likely. A 30%
chance of a heart attack matters more than a 60% chance of a cold. The chatbot
applies the same rule to urgency.

### 8.3 Hospital locator (`hospital_service.py`)
- **Location:** the city is geocoded with Nominatim, or the browser's
  location (`lat`/`lon`) is used directly.
- **Search:** Nominatim box searches for hospitals, clinics and doctors
  widen from 3 to 8 to 20 km. There are also targeted queries for the needed
  specialty (e.g. "heart" for Cardiology).
- **Filtering:** veterinary, dental, Ayurvedic and homeopathic facilities are
  excluded. For emergencies, single-specialty places (maternity, eye, skin,
  dialysis and similar) are excluded as well.
- **Ranking:** for High-severity conditions, facilities with an emergency
  department come first. Otherwise the order is specialty-matched hospitals,
  then matched clinics, then other hospitals, then other clinics. Each group
  is sorted by distance.
- **Data shown:** each result has its real address, phone and website when
  OSM has them, the distance, a Google Maps directions link and an OSM link.
  Nothing is invented.
- **Usage policy:** an identifying User-Agent (`OSM_USER_AGENT`), at most
  1 request per second, and a 1-hour cache.

---

## 9. Supporting Modules (Auth, Dashboard, Reports)

- **Auth (JWT):** register and login return a signed JWT, which protected
  endpoints require. Passwords are hashed with bcrypt.
- **Dashboard:** the user's prediction history becomes charts (disease
  frequency, risk breakdown, confidence trend) built with Recharts.
- **History and reports:** every prediction is stored and can be turned into
  a downloadable `.txt` report.
- **Database tables:** `users`, `prediction_history`, `chat_history`,
  `chat_sessions`, `reports` and `uploaded_images`.

---

## 10. Why These Choices Over Alternatives (Summary)

| Layer | We chose | Over | Because |
|---|---|---|---|
| Frontend | React + Vite | Angular / CRA / Next | Fast and light, and suits a SPA |
| Backend | FastAPI | Flask / Django | Async, auto-docs, built-in validation |
| Symptom model | Residual MLP | LogReg / RandomForest | Better on short inputs, uses age/sex, calibrated; LogReg kept as fallback |
| Model serving | NumPy / ONNX | PyTorch in the API | Small image, CPU-only, no heavy dependencies |
| Chatbot | Info-gain questioning | LLM | Offline, private, deterministic, measurable |
| Image model | ConvNeXt-Tiny | EfficientNet-B0 / ResNet-50 | Best validation result in backbone selection |
| Hospitals | OpenStreetMap Nominatim | Google Places / Overpass | Real data with no key; Overpass servers were unreliable |
| Guidance | Curated knowledge base | Generative AI | Control over medical content |
| Database | SQLite → PostgreSQL | MongoDB | Relational data, easy dev → prod switch |

---

## 11. Limitations & Honesty

1. **Educational project, not medical software.**
2. **The training data is simulated.** DDXPlus is synthetic, and the 12
   extension conditions come from hand-authored frequencies.
3. **Coverage is limited.** There are 61 conditions, mostly respiratory,
   cardiac, infectious and emergency. Nothing outside them can be predicted;
   `fit_warning` only flags it.
4. **The skin model is modest.** It scores about 46% top-1 and 85% top-3 per
   case, over 8 classes.
5. **Hospital data quality** depends on OpenStreetMap coverage in the user's
   area.
6. **There is no unit test suite.** Quality is measured with the evaluation
   scripts in `scripts/`.
7. `SECRET_KEY` must be set to a real secret before any deployment.

---

## 12. How to Run & Retrain

**Run (local dev):** double-click **`start-carebot.bat`** (or the CareBot
desktop shortcut), or press **Ctrl+Shift+B** in VS Code. To start each server
by hand:
```bash
# Backend
cd backend
venv\Scripts\activate                 # Windows
uvicorn app.main:app --reload --port 8000

# Frontend (second terminal)
cd frontend
npm run dev                           # http://localhost:5173
```

**Rebuild the data and retrain** (training needs `scripts/requirements-train.txt`):
```bash
pip install -r backend/requirements.txt -r scripts/requirements-train.txt --extra-index-url https://download.pytorch.org/whl/cpu

python scripts/prepare_ddxplus.py --download      # DDXPlus → datasets/ddxplus_processed/
python scripts/build_extended_dataset.py          # +12 conditions → datasets/carebot_processed/
python scripts/train_deep_model.py --save         # disease_mlp.npz/.json (used by the API)
python scripts/train_model.py                     # logistic-regression fallback
python scripts/build_symptom_likelihoods.py       # chatbot questions + fit warning

python scripts/prepare_scin.py                    # SCIN skin photos
python scripts/prepare_fitzpatrick.py             # optional extra training photos
python scripts/train_image_model.py --backbone convnext_tiny --extra fitz17k --save

python scripts/evaluate_chatbot.py --patients 1000
python scripts/evaluate_fit_check.py
```

**Docker (both services):**
```bash
docker-compose up --build
```

---

*CareBot AI shows a complete, honest AI application: public datasets → deep
learning models → lightweight serving → API → interactive UI, with each
choice measured and justified.*
