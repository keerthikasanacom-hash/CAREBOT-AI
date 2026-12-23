# CareBot AI — Architecture

## Overview

```
                              CareBot AI
                                   |
     +-----------------------------+------------------------------+
     |                             |                              |
 Frontend                      Backend                        AI engine
 React + Vite SPA              FastAPI                        deep MLP (NumPy) · info-gain chatbot
     |                             |                          ConvNeXt CNN (ONNX) · OSM hospital search
     +--------- Database (SQLite / PostgreSQL via SQLAlchemy) -----+
```

## Request flow

1. The React SPA (`frontend/`) calls the FastAPI backend (`backend/`) over
   REST. It authenticates with a JWT kept in `localStorage` and sent as a
   `Bearer` token on every request (`frontend/src/services/api.js`).
2. FastAPI routers (`backend/app/routers/`) validate the request with Pydantic
   schemas, call the services layer (`backend/app/services/`), then save
   results through SQLAlchemy models (`backend/app/models.py`).
3. **Disease prediction** (`ml_service.py`) runs a residual MLP trained with
   PyTorch (`scripts/train_deep_model.py`) and exported to
   `models/disease_mlp.{npz,json}`. The forward pass is re-implemented in
   NumPy, so the API does not need PyTorch. Inputs are 277 binary
   symptom/risk-factor features plus optional age and sex, and the model
   ranks 61 conditions. If the MLP files are missing, the service falls back to
   the scikit-learn logistic regression in `models/disease_model.joblib`.
4. **The chatbot** (`chatbot_service.py` + `inquiry_service.py`) runs offline:
   - It extracts symptoms the user mentions or denies with
     keyword/synonym matching.
   - It combines the MLP with per-condition symptom frequencies
     (`models/symptom_likelihoods.npz`) into a probability over the 61
     conditions.
   - It asks the yes/no question with the highest expected information gain.
   - It stops when one condition is at least 90% likely, an emergency
     condition reaches 50%, or after 8 questions.
   - Conversation state is saved per session in the `chat_sessions` table.
5. **Image detection** (`image_service.py`) runs a ConvNeXt-Tiny CNN
   fine-tuned on SCIN smartphone photos (plus Fitzpatrick17k images) and
   exported to ONNX (`models/image_model/skin_cnn.onnx`). It runs with
   onnxruntime and test-time mirror augmentation. Unsuitable images are
   rejected; if the trained model is unavailable, the API returns 503 rather
   than substituting a heuristic. Photos and results are processed transiently.
6. **Hospital locator** (`hospital_service.py`) geocodes the city and searches
   for real hospitals and clinics through OpenStreetMap's Nominatim API. Its
   search box widens from 3 to 8 to 20 km until it finds enough results.
   Results are ranked by the specialty the predicted condition needs, or by
   emergency department for High-severity conditions. Requests are limited to
   1 per second and cached for 1 hour, per the OSM usage policy.
7. **Guidance** comes from a curated knowledge base
   (`datasets/disease_info.json`). For each condition it holds the description,
   urgency, do-now steps, home remedies, things to avoid, when to see a
   doctor, emergency signs, specialty, severity and ICD-10 code.

## Data and model pipeline

```
DDXPlus raw ──prepare_ddxplus.py──▶ ddxplus_processed/ (49 conditions)
                                         │
                       build_extended_dataset.py (+12 knowledge-based conditions)
                                         ▼
                              carebot_processed/ (61 conditions, 277 features)
                     ┌───────────────────┼──────────────────────┐
          train_deep_model.py      train_model.py      build_symptom_likelihoods.py
                     ▼                   ▼                      ▼
          disease_mlp.npz/.json   disease_model.joblib   symptom_likelihoods.npz
          (used by the API)       (fallback)             (chatbot questions + fit warning)

SCIN ──prepare_scin.py──┐
Fitzpatrick17k ──prepare_fitzpatrick.py──┴──train_image_model.py──▶ image_model/skin_cnn.onnx
```

## Why these design choices

- **Train in PyTorch, serve in NumPy/ONNX.** The backend image stays small
  (no PyTorch or TensorFlow), and the same models run on any CPU.
- **A deep MLP over logistic regression.** It is slightly more accurate on
  realistic short inputs (78.8% vs 78.1% top-1 on 2–5 symptoms), and it uses
  age and sex (79.8% top-1 when they are given). Its confidences are
  temperature-calibrated (ECE ≈ 0.005).
- **An offline information-gain chatbot over a hosted LLM.** No API key, no
  cost and no health text sent to a third party. It is deterministic, and
  every question can be traced to the probability model. In simulation it
  clearly beats random questions (see `scripts/evaluate_chatbot.py`).
- **A "doesn't fit" warning.** A classifier always ranks its known conditions,
  so `fit_warning` flags when the reported symptoms are rare in all of the top
  3. That gives the app a way to say "this may be something else".
- **OpenStreetMap over Google Places.** It returns real facilities with no API
  key or billing. Nominatim was chosen over Overpass because the public
  Overpass servers were often overloaded during testing.
- **SQLite by default, PostgreSQL for production.** Local development needs
  no setup, and production only needs a different `DATABASE_URL`.
- **JWT auth.** Stateless auth suits a SPA and API deployed separately.
- **A services layer.** ML, NLP, image and hospital logic lives outside the
  routers, so each piece can be tested or replaced without touching HTTP code.

## Known limitations and upgrade paths

| Module | Current state | Next step |
|---|---|---|
| Disease model | DDXPlus is simulated. The 12 extension conditions are sampled from hand-authored symptom frequencies. | Validate against real, clinician-labelled cases. |
| Image detection | 8 classes, 45.7% top-1 / 84.8% top-3 per case on SCIN test cases | More labelled phone photos, especially for weak classes (insect bite, tinea). |
| Chatbot | Keyword/synonym extraction | An LLM could handle free-text extraction only, with the information-gain questioning kept as it is. |
| Hospital locator | Public Nominatim (rate-limited) | Your own Nominatim instance (`NOMINATIM_URL`) for heavy traffic. |
| Reports | Plain-text `.txt` | PDF output (e.g. `reportlab`). |
| Tests | Evaluation scripts only, no unit test suite | Add pytest coverage for the services. |
