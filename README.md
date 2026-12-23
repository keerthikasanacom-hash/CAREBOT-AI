# 🏥 CareBot AI

An intelligent healthcare assistant combining Machine Learning, Deep Learning, and NLP
for preliminary health assessment, education, and guidance.

**CareBot AI does not replace doctors.** It provides preliminary health assessments,
educational information, and guidance to help users make informed decisions about
seeking medical care.

## What's included

| Module | Status |
|---|---|
| Disease prediction (deep learning) | ✅ Fully working. A residual MLP trained on DDXPlus plus 12 CareBot conditions: 61 conditions, 277 symptoms/risk factors, optional age & sex. It scores 78.8% top-1 / 93.8% top-3 from only 2–5 symptoms. |
| AI chatbot | ✅ Fully working. It extracts symptoms (and denials) from text, then asks the most informative yes/no follow-up questions (information gain). Simulated on 1,000 held-out patients, it scores 85.9% top-1 / 95.8% top-3 after ~4.5 questions, vs 28.8% from the opening symptom alone (`scripts/evaluate_chatbot.py`). No API key required. |
| Image-based detection | ✅ Working. A ConvNeXt-Tiny CNN fine-tuned on SCIN dermatologist-labelled phone photos, run via ONNX. It covers 8 skin-condition classes and scores 45.7% top-1 / 84.8% top-3 per case. |
| "Doesn't fit" warning | ✅ Flags when the symptoms are unusual for all of the top predictions (1.0% false alarms). |
| Recommendation engine | ✅ Fully working: urgency, do-now steps, home remedies, things to avoid, when to see a doctor, and emergency signs per condition |
| Risk assessment | ✅ Fully working: Low / Medium / High, escalated when an emergency condition is in the top 3 |
| Hospital locator | ✅ Real hospitals & clinics from OpenStreetMap (no API key) — by city or browser location, ranked by the specialty or emergency care a prediction needs |
| User dashboard | ✅ Fully working — charts via Recharts |
| Reports | ✅ Fully working — generate + download as `.txt` |
| Auth (JWT) | ✅ Fully working |

## Project structure

```
CareBot/
├── frontend/        React + Vite + Tailwind SPA
├── backend/          FastAPI app (routers, services, models, auth)
├── datasets/         DDXPlus (raw + processed), CareBot extension, SCIN/Fitzpatrick manifests, disease info
├── models/            Trained models: disease MLP (.npz), skin CNN (.onnx), LogReg fallback (.joblib)
├── docs/              Architecture, API, full documentation, code walkthrough, study guide
├── database/          SQLite file + uploaded images live here at runtime
├── scripts/           Dataset preparation, training and evaluation scripts
├── start-carebot.bat  One-click launcher (Windows)
├── docker-compose.yml
└── README.md
```

## Quick start (local dev)

**Windows shortcut:** once the backend venv and `npm install` are set up,
double-click `start-carebot.bat` or the **CareBot** desktop shortcut. It
starts both servers and opens http://localhost:5173. In VS Code, Ctrl+Shift+B
does the same.

### 1. Backend

```bash
cd backend
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Trained models are already in models/. Retraining is optional (see below).

# Run the API
cd backend
cp .env.example .env            # edit SECRET_KEY etc. for production
uvicorn app.main:app --reload --port 8000
```

The API is now live at `http://localhost:8000`, with interactive docs at
`http://localhost:8000/docs`.

### 2. Frontend

```bash
cd frontend
npm install
cp .env.example .env            # points VITE_API_URL at the backend
npm run dev
```

The app is now live at `http://localhost:5173`.

### 3. Docker (both services)

```bash
docker-compose up --build
```

## Retraining / extending the ML model

**Dataset:** [DDXPlus](https://figshare.com/articles/dataset/DDXPlus_Dataset/20043374)
(Fansi Tchango et al., *DDXPlus: A New Dataset for Automatic Medical Diagnosis*,
NeurIPS 2022 Datasets & Benchmarks, CC-BY 4.0) — 1,292,579 synthetic patients
generated from a medical knowledge base, with official train / validate / test splits.

Training needs PyTorch, which the API itself does not:

```bash
pip install -r backend/requirements.txt -r scripts/requirements-train.txt --extra-index-url https://download.pytorch.org/whl/cpu

python scripts/prepare_ddxplus.py --download   # DDXPlus (~180MB) → datasets/ddxplus_processed/
python scripts/build_extended_dataset.py       # +12 conditions → datasets/carebot_processed/
python scripts/train_deep_model.py --save      # models/disease_mlp.npz/.json (used by the API)
python scripts/train_model.py                  # logistic-regression fallback
python scripts/build_symptom_likelihoods.py    # chatbot questions + fit warning
python scripts/prepare_scin.py                 # SCIN skin photos
python scripts/train_image_model.py --backbone convnext_tiny --extra fitz17k --save
```

- `scripts/prepare_ddxplus.py` maps DDXPlus's 223 coded evidences to readable
  features (e.g. `E_91` → `fever`, with pain locations grouped into body
  regions) and gives the 49 conditions patient-friendly names.
- `scripts/build_extended_dataset.py` adds 12 common conditions DDXPlus lacks:
  dengue, malaria, typhoid, chikungunya, migraine, tension headache, UTI,
  gastroenteritis, hepatitis, diabetes, chickenpox and measles. It samples
  synthetic patients from hand-authored symptom frequencies (WHO/CDC/NHS),
  the same method DDXPlus used. The result is 61 conditions and 277 features.
- `scripts/train_deep_model.py` trains a **residual MLP** in PyTorch. Every
  epoch shows each patient with a new random subset of 1–8 symptoms, and age
  and sex are optional inputs. Confidences are temperature-calibrated. The
  backend runs the exported weights in NumPy, and falls back to the
  logistic regression from `scripts/train_model.py` if they are missing.
- `datasets/disease_info.json` holds the description, urgency, guidance,
  specialty and severity shown for each condition.

Results on the official held-out test set (165,729 patients, `models/disease_mlp.json`):

| Input given to the model | MLP top-1 | MLP top-3 | LogReg top-1 |
|---|---|---|---|
| 2–5 symptoms, no risk factors (typical CareBot use) | 78.8% | 93.8% | 78.1% |
| 2–5 symptoms + age & sex | 79.8% | 94.3% | 78.5% |
| 3–6 symptoms + some risk factors | 93.8% | 99.3% | 93.7% |
| Complete patient record | 99.4% | 99.99% | 99.3% |

**Limitations:** DDXPlus is simulated, not real patient records, and the 12
extension conditions use estimated symptom frequencies. The model covers 61
mostly respiratory, cardiac, infectious and emergency conditions. The "doesn't
fit" warning catches only some illnesses outside them (17.1% in
simulation). The skin CNN is modest (8 classes, ~46% top-1). For
education/demo use only.

The first version of CareBot (a 40-disease synthetic dataset with a
RandomForest) has been removed from the working tree. It is still available
in git history (commit `1c62290`).

## Deployment (per the original spec)

- **Frontend** → Vercel (`npm run build`, deploy `frontend/dist`)
- **Backend** → Render or Railway (`Dockerfile` included, or run
  `uvicorn app.main:app --host 0.0.0.0 --port $PORT`)
- **Database** → SQLite for dev; set `DATABASE_URL` to a PostgreSQL
  connection string for production (SQLAlchemy handles both transparently)

## Tech stack

**Frontend:** React, Vite, Tailwind CSS, React Router, Axios, Recharts, Framer Motion, Lucide Icons
**Backend:** FastAPI, SQLAlchemy, Pydantic, Uvicorn, JWT (python-jose), Passlib/bcrypt
**ML (runtime):** NumPy (disease MLP), onnxruntime (skin CNN), scikit-learn (fallback), Pillow
**ML (training):** PyTorch, torchvision, ONNX, Pandas, SciPy
**External data:** OpenStreetMap Nominatim (hospitals, no API key)
**Database:** SQLite (dev) / PostgreSQL (prod)

## Disclaimer

CareBot AI is an educational/demo project. All predictions, risk levels, and
recommendations are AI-generated and are **not** a medical diagnosis. Always
consult a licensed healthcare professional for medical concerns. In an
emergency, contact your local emergency services immediately.
