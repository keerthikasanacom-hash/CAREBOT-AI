# CareBot AI - Complete Code Explanation

**A file-by-file walkthrough of the codebase.** It explains what each file
does, how the code works, the architecture, and every technology used and
why.

> CareBot AI is an educational full-stack project. It provides *preliminary*
> health guidance and is **not** a medical diagnosis. This document explains
> how it is built.

---

# PART 1 - Architecture & Technology Stack

## 1.1 What the project is

CareBot is a **client-server web application** made of two programs:

- **Frontend** (`frontend/`): a **React** single-page app that runs in the
  browser.
- **Backend** (`backend/`): a **FastAPI** (Python) server. It runs the trained
  models and holds the business logic, the database and security.

They talk over **HTTP using JSON**. Models are trained offline by the Python
scripts in `scripts/` and saved to `models/`. The backend only *loads* them.

```
   BROWSER (React SPA)                         SERVER (FastAPI)
  +--------------------+                      +---------------------------+
  |  Pages / Components|   HTTP request       |  Routers (URLs)           |
  |  Axios (api.js)    | --- JSON + JWT ----> |     |                     |
  |                    |                      |     v                     |
  |                    | <--- JSON response - |  Services (logic)         |
  +--------------------+                      |     |                     |
                                              |     v                     |
                                              |  models/ (MLP, CNN) + DB  |
                                              +---------------------------+
                                                    ^
                         scripts/ (offline training) |
```

## 1.2 The request lifecycle (one click, end to end)

When a user selects symptoms and clicks **Predict**:

1. `Predictor.jsx` calls `predictApi.predict(selected, {age, sex})`.
2. `api.js` sends `POST /predict` and attaches the **JWT**.
3. FastAPI routes it to `routers/predict.py`. The `get_current_user`
   dependency checks the token first, and an invalid token gets a 401.
4. The router calls `ml_service.predict_disease()`.
5. `ml_service` turns the symptoms into a 277-long 0/1 vector, adds the age
   and sex inputs, and runs the **residual MLP** forward pass in NumPy. It
   returns the top 3 conditions, the risk level, guidance for each condition
   and a possible "doesn't fit" warning.
6. The router **saves the prediction to the database** and returns JSON.
7. `Predictor.jsx` shows the results and fetches real hospitals for the
   needed specialty.

Every feature follows this shape:
**page -> api.js -> router -> service -> (model / database) -> back**.

## 1.3 Full technology stack and why

### Frontend

| Technology | Version | Role | Why chosen (vs alternative) |
|---|---|---|---|
| React | 18.3 | UI library | Component-based UI. Over Angular (heavier) / vanilla JS. |
| Vite | 5.4 | Build tool + dev server | Instant hot reload. Over Create React App (deprecated). |
| React Router | 6.27 | Page navigation | Standard SPA routing. |
| Tailwind CSS | 3.4 | Styling | Fast, consistent utility classes. Over Bootstrap. |
| Axios | 1.7 | HTTP client | Interceptors attach the JWT and handle logout. |
| Recharts | 2.13 | Charts | Declarative React charts for the dashboard. |
| Framer Motion | 11 | Animations | Smooth transitions. |
| Lucide React | 0.453 | Icons | Lightweight SVG icons. |

### Backend

| Technology | Role | Why chosen (vs alternative) |
|---|---|---|
| FastAPI | Web framework | Async, auto-validation, auto-generated docs. Over Flask / Django. |
| Uvicorn | ASGI server | Runs the async app. |
| Pydantic | Schemas | Validates every request and response. |
| SQLAlchemy | ORM | Same code on SQLite (dev) and PostgreSQL (prod). |
| python-jose | JWT | Stateless auth. |
| passlib + bcrypt | Password hashing | Slow, salted hashing. |

### Machine Learning & Data

| Technology | Where | Why |
|---|---|---|
| PyTorch + torchvision | `scripts/` (training only) | Trains the disease MLP and fine-tunes the skin CNN. |
| NumPy | `ml_service.py`, `inquiry_service.py` | Runs the exported MLP and the chatbot maths without PyTorch. |
| ONNX + onnxruntime | `image_service.py` | Runs the skin CNN on CPU with no deep learning framework. |
| scikit-learn + joblib | `train_model.py`, fallback in `ml_service.py` | Logistic-regression baseline and fallback model. |
| Pillow | `image_service.py` | Decoding, EXIF orientation, resizing and cropping. |
| pandas | `scripts/` | Dataset preparation. |

### Database & Infrastructure

| Technology | Role | Why |
|---|---|---|
| SQLite | Dev database | Needs no setup. |
| PostgreSQL | Prod database (optional) | Switch via `DATABASE_URL`. |
| Docker + docker-compose | Containers | Reproducible deployment. |
| OpenStreetMap Nominatim | Hospital search | Real data, no API key. |

---

# PART 2 - Backend, File by File

## 2.0 Backend structure

```
backend/
  app/
    main.py              # app entry point, wires everything together
    database.py          # DB engine + session
    models.py            # 6 database tables (SQLAlchemy ORM)
    core/
      config.py          # settings loaded from .env
      security.py        # password hashing + JWT auth
    schemas/
      schemas.py         # Pydantic request/response shapes
    routers/             # HTTP layer (URL -> function)
      auth.py  predict.py  chat.py  image.py
      hospitals.py  dashboard.py  history.py  reports.py
    services/            # business logic
      ml_service.py        # disease MLP, risk level, fit warning, guidance
      chatbot_service.py   # symptom extraction + conversation flow
      inquiry_service.py   # probabilities + information-gain questions
      image_service.py     # skin CNN (ONNX) + quality checks + fallback
      hospital_service.py  # OpenStreetMap hospital search
  requirements.txt       # runtime dependencies (no PyTorch)
  Dockerfile
```

**The layering principle:** routers are *thin* (they handle HTTP) and
services are *thick* (they hold the logic).

## 2.1 `core/config.py` - central settings

```python
BASE_DIR = Path(__file__).resolve().parent.parent.parent  # backend/
PROJECT_ROOT = BASE_DIR.parent                            # CareBot/
load_dotenv(BASE_DIR / ".env")

class Settings:
    SECRET_KEY   = os.getenv("SECRET_KEY", "dev-secret-key-change-me")
    DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{PROJECT_ROOT/'database'/'carebot.db'}")
    MODELS_DIR   = PROJECT_ROOT / "models"
    DATASETS_DIR = PROJECT_ROOT / "datasets"
    UPLOADS_DIR  = PROJECT_ROOT / "database" / "uploaded_images"
```

One `settings` object is imported everywhere. Switching between dev and prod
means editing `.env`, not code. Two variables are read directly by
`hospital_service.py`: `OSM_USER_AGENT` (an identifying User-Agent for
OpenStreetMap) and `NOMINATIM_URL` (to point at your own Nominatim server).

## 2.2 `database.py` - the database connection

```python
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(settings.DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
```

`get_db()` is a **dependency**. It gives each request a fresh session and
always closes it afterwards.

## 2.3 `models.py` - the 6 database tables

| Class (table) | Purpose | Important columns |
|---|---|---|
| `User` (users) | Accounts | email (unique), **hashed_password** |
| `PredictionHistory` (prediction_history) | Every prediction (Predictor or chatbot) | symptoms, top_prediction, confidence, all_predictions, risk_level |
| `ChatHistory` (chat_history) | Every chat message | session_id, role, message |
| `ChatSession` (chat_sessions) | Chatbot state per conversation | session_id, **state** (JSON), prediction_id |
| `Report` (reports) | Generated text reports | title, content |
| `UploadedImage` (uploaded_images) | Image uploads | filename, predicted_class, confidence |

`User` has `relationship(..., cascade="all, delete-orphan")` links to its
predictions, chats, reports and images, so deleting a user deletes their data.
`ChatSession.state` stores the conversation as JSON: confirmed, denied and
unsure symptoms, questions asked and the pending question. That lets the
chatbot continue where it left off on the next request.

## 2.4 `core/security.py` - authentication

```python
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")

def create_access_token(data, expires_delta=None):
    to_encode = {**data, "exp": datetime.now(timezone.utc) + (expires_delta or timedelta(minutes=60))}
    return jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.ALGORITHM)

def get_current_user(token=Depends(oauth2_scheme), db=Depends(get_db)):
    payload = decode_access_token(token)     # verifies signature + expiry
    user = db.query(models.User).filter(models.User.id == int(payload["sub"])).first()
    if user is None: raise credentials_exception
    return user
```

1. Register or login creates a **JWT** holding the user id (`sub`) and an
   expiry, signed with `SECRET_KEY`.
2. The browser sends it with every request.
3. `get_current_user` verifies it and loads the user. Any endpoint that
   declares `Depends(get_current_user)` is protected.

## 2.5 `schemas/schemas.py` - the API contract

```python
class PredictRequest(BaseModel):
    symptoms: List[str] = Field(..., min_length=1)
    age: Optional[int] = Field(None, ge=0, le=120)
    sex: Optional[Literal["male", "female"]] = None

class ConditionDetail(BaseModel):          # guidance for one condition
    disease: str; confidence: float; description: str
    typical_course: Optional[str] = None
    urgency: Literal["emergency", "urgent", "soon", "self_care"] = "soon"
    do_now: List[str] = []; home_remedies: List[str] = []; avoid: List[str] = []
    see_doctor_if: List[str] = []; emergency_signs: List[str] = []
    specialty: str = "General Medicine"; severity: str = "Medium"

class PredictResponse(BaseModel):
    predictions: List[DiseasePrediction]   # top 3
    top_prediction: str; risk_level: str
    description: str; precautions: List[str]; home_remedies: List[str] = []
    recommended_specialty: str = "General Medicine"
    condition_details: List[ConditionDetail] = []
    fit_warning: Optional[str] = None      # "symptoms don't fit these conditions"
    disclaimer: str = "This is an AI-generated preliminary assessment..."
```

The file also defines `ChatResponse` (reply, extracted and ruled-out
symptoms, follow-up question, quick replies, question count, prediction),
`ImageDetectResponse` (top 3, recommendation, quality warning,
`is_placeholder_model`), and `HospitalOut` / `HospitalSearchResponse`. In
those last two, optional fields stay `None` when OpenStreetMap has no data,
and nothing is invented.

## 2.6 `main.py` - the application entry point

```python
Base.metadata.create_all(bind=engine)   # create tables on startup
app = FastAPI(title=settings.PROJECT_NAME, ...)
app.add_middleware(CORSMiddleware, allow_origins=[settings.FRONTEND_ORIGIN, "http://localhost:5173", ...])
for r in [auth, predict, chat, image, dashboard, history, reports, hospitals]:
    app.include_router(r.router)
```

**CORS** lets the page at `localhost:5173` call the API at `localhost:8000`.
There are also `GET /` and `GET /health` endpoints for health checks.

## 2.7 The routers (HTTP layer)

### `routers/auth.py` - register / login / me
- **Register** rejects duplicate emails, hashes the password, saves the user
  and returns a token.
- **Login** verifies the hash. A wrong email and a wrong password get the
  same 401, so the response doesn't reveal which one was wrong.
- **`/me`** returns the current user. The frontend uses it to check that a
  saved token is still valid.

### `routers/predict.py` - disease prediction
```python
result = ml_service.predict_disease(payload.symptoms, age=payload.age, sex=payload.sex)
db.add(models.PredictionHistory(user_id=current_user.id, symptoms=json.dumps(payload.symptoms),
       top_prediction=result["top_prediction"], ...))
db.commit()
return PredictResponse(..., condition_details=result["condition_details"], fit_warning=result["fit_warning"])
```
`GET /symptoms` returns all 277 feature IDs for the symptom search box.

### `routers/chat.py` - the chatbot endpoint
1. It loads (or creates) the `ChatSession` for `session_id` and reads its
   JSON `state`.
2. It calls `chatbot_service.handle_message(message, state)`.
3. It saves both messages to `ChatHistory` and writes the new state back.
4. When the check finishes, it saves **one** `PredictionHistory` row per
   conversation. If the user adds symptoms afterwards, that same row is
   updated instead of duplicated (tracked through `session.prediction_id`).

### `routers/image.py` - image upload & analysis
```python
if file.content_type not in ALLOWED_CONTENT_TYPES: raise HTTPException(400, ...)  # jpg/png/webp
if len(image_bytes) > 10 * 1024 * 1024:           raise HTTPException(400, ...)  # 10 MB cap
result = image_service.classify_image(image_bytes)
# save file under database/uploaded_images/ + UploadedImage row
```
The `note` it returns depends on `is_placeholder_model`. It describes either
the SCIN-trained CNN or the heuristic fallback.

### `routers/hospitals.py` - real hospital search
```python
@router.get("/hospitals/for-disease")
def get_hospitals_for_disease(disease, city=None, lat=None, lon=None, emergency=False, ...):
    info = ml_service.get_disease_info(disease)
    specialty = info.get("specialty", "General Medicine")
    emergency = emergency or info.get("severity") == "High" or "Emergency" in specialty
    return _search(city, lat, lon, specialty=specialty, emergency=emergency)
```
`_search` turns `HospitalLookupError`s (city not found, OSM unavailable) into
clean HTTP errors. The frontend sends `emergency=true` when the overall risk
is High because of a *runner-up* condition.

### `routers/dashboard.py` - analytics
It aggregates the user's history with `Counter`: disease frequency, risk
breakdown, a confidence trend (the last 30 predictions) and the 10 most recent
predictions.

### `routers/history.py` - past predictions
Returns predictions newest first (`limit` defaults to 50). JSON columns are
parsed back into lists.

### `routers/reports.py` - generate & download reports
`_build_report_text()` formats a saved prediction (patient, symptoms,
predictions, risk and disclaimer). `/generate/{id}` stores the report, and
`/download` streams it as a `.txt` attachment.

## 2.8 The services (business logic)

### `services/ml_service.py` - the prediction core

**Loading (`_load`)** happens once per process. It prefers the deep model and
falls back to logistic regression:
```python
if (MODELS_DIR / "disease_mlp.npz").exists() and (MODELS_DIR / "disease_mlp.json").exists():
    cfg = json.load(...);  _mlp = {"cfg": cfg, "w": dict(np.load(...))}
    _symptoms, _classes = cfg["features"], cfg["classes"]      # 277 features, 61 classes
elif (MODELS_DIR / "disease_model.joblib").exists():
    model = joblib.load(...)                                    # LogisticRegression fallback
```

**The NumPy forward pass** mirrors `DiseaseMLP` in `scripts/train_deep_model.py`
exactly:
```python
h = linear(concat(x, demographics(age, sex)), "inp")
for i in range(cfg["blocks"]):                    # 3 residual blocks
    z = layer_norm(h, f"blocks.{i}.norm")
    h = h + linear(gelu_tanh(linear(z, f"blocks.{i}.fc1")), f"blocks.{i}.fc2")
logits = linear(layer_norm(h, "norm"), "out") / cfg["temperature"]
proba = softmax(logits)
```
`_demographics()` builds 10 inputs: age/100, a one-hot age bucket, an
age-known flag, is-female and a sex-known flag. Unknown values are zeros with
the flag off, which is exactly how the model saw them in training.

**`predict_disease(symptoms, top_k=3, age, sex)`:**
1. It normalises each symptom ("Sore Throat" becomes `sore_throat`) and builds
   the 0/1 vector.
2. If no symptom is recognised, it returns a friendly "Unknown" response.
3. It runs the MLP (or the fallback) and takes the top 3.
4. It attaches guidance: `condition_detail()` for each of the top 3, read from
   `datasets/disease_info.json`.
5. It computes `risk_level` and `fit_warning`.

**`_risk_level`** starts from the top condition's severity, then escalates to
**High** if any High-severity condition in the top 3 has ≥ 25% probability.

**`fit_warning`** looks up `P(symptom | condition)` in the likelihood table.
A reported symptom is "unexplained" if it appears in fewer than 3% of patients
for *every* top-3 condition. If at least a third of the symptoms are
unexplained, the user is warned that the illness may be one CareBot doesn't
know. Generic parent features (`pain`, `swelling`, `skin_rash_or_lesion`) are
ignored for this check.

### `services/chatbot_service.py` - extraction + conversation

**Extraction:**
- **Normalisation:** lowercase, with punctuation and apostrophes turned into
  spaces. Phrases and user text are normalised the same way, so "can't
  breathe" matches.
- **Matching:** whole-word regex (`\brash\b`), so "rash" doesn't match inside
  "crash". It uses the hand-written `SYNONYMS` plus every feature name with
  underscores read as spaces.
- **Clause-aware negation:** text is split on `, . ; : ! ?`. For each match,
  up to 5 preceding words are scanned for cues (`no`, `not`, `don`,
  `without`...). Scope breakers (`but`, `and`, `with`...) stop the scan.
  `or` deliberately does not, so "no fever or cough" denies both.

```python
def extract_symptom_mentions(text) -> (present, denied):
    # "no fever but a bad cough" -> (["cough"], ["fever"])
```

**Conversation (`handle_message(message, state)`):**
1. "Start a new check" or "reset" clears the state.
2. An **emergency phrase** that isn't negated ("crushing chest", "can't
   breathe", "suicidal"...) gets an immediate "call emergency services" reply.
   "No chest pain" does not trigger it.
3. `parse_answer()` reads yes / no / not sure / "show results now" as the
   answer to the pending question. `_implies()` treats "No, but my head hurts"
   to "pain anywhere?" as a yes.
4. Volunteered symptoms are merged into the confirmed and denied sets.
5. It asks `inquiry_service` for the posterior, the best next question and
   whether to stop.
6. Each question is sent as "Question n of up to 8" with quick replies.
7. When the check stops, the result has the same shape as `predict_disease`
   output (via `_final_prediction`), plus a summary reply with an urgency
   sentence.

### `services/inquiry_service.py` - the questioning engine

It loads `models/symptom_likelihoods.npz`: `P(feature | condition)` for all
61 conditions × 277 features, computed from the training patients. On load it
checks that the feature order matches the model.

```python
def posterior(positives, negatives, age=None, sex=None):
    # MLP(d | positives) x prod over denied f of (1 - P(f|d)), normalised
    # likelihoods clipped to [0.08, 0.92] so one wrong answer can't zero a condition

def best_question(post, positives, negatives, asked):
    # for each unasked feature f:
    #   p_yes = sum_d post[d] * P(f|d)
    #   gain  = H(post) - [p_yes * H(post|yes) + (1-p_yes) * H(post|no)]
    # return the f with the largest gain, phrased as a readable question

def should_stop(post, n_questions, next_q):
    # stop if top >= 0.90 (after >= 3 questions), an emergency condition >= 0.50,
    # gain < 0.01 bits, or 8 questions asked
```

Question wording comes from `_CUSTOM_QUESTIONS` (e.g. "Is the pain sharp or
stabbing, like a knife?") and `_REGION_TEXT` for body regions. The constants
were tuned by simulation in `scripts/evaluate_chatbot.py`, with and without
noisy answers.

### `services/image_service.py` - skin CNN + fallback

```python
def classify_image(image_bytes):
    cnn = _try_load_cnn()            # onnxruntime session for models/image_model/skin_cnn.onnx
    if cnn is not None:
        try: return _classify_with_cnn(cnn, image_bytes)
        except Exception: log.exception(...)
    return _classify_heuristic(image_bytes)   # placeholder, flagged is_placeholder_model=True
```

**`_cnn_input`** reproduces the training-time evaluation transform: fix EXIF
orientation, resize the shorter side to 256, center-crop to 224, apply
ImageNet mean/std, and convert to NCHW layout.

**`_classify_with_cnn`** runs the original and the mirrored image in one batch
(test-time augmentation) and averages the logits. It then divides by the
calibrated temperature, applies softmax, takes the top 3 of the 8 classes, and
picks a recommendation from `RECOMMENDATIONS`.

**`_quality_warning`** uses simple pixel statistics: a low skin-colour
fraction ("not a clear photo of skin"), a very dark image, glare or
overexposure, or low edge energy (blurry). With the CNN, a top-1 confidence
under 35% also produces an "isn't confident" warning.

**The heuristic fallback** scores redness, texture, spottiness, brown patches
and heterogeneity with hand-tuned weights, then applies softmax. It exists so
the feature still works without the model file, and it is clearly labelled.

### `services/hospital_service.py` - OpenStreetMap search

```python
def resolve_location(city, lat, lon):     # coordinates as given, or geocode the city via Nominatim
def find_hospitals(lat, lon, specialty=None, emergency=False, limit=...):
    for half_km in [3, 8, 20]:            # widen the search box until enough results
        # bounded Nominatim searches for hospital / clinic / doctors,
        # plus a specialty keyword query ("heart", "ENT", "children"...)
        # parse -> filter (no vet/dental/ayurvedic/homeopathic; no maternity/eye/... for emergencies)
        # deduplicate by OSM id and similar name+position
    # rank: emergency -> ED first; else specialty-matched hospitals, matched clinics, other hospitals, clinics
    # each group sorted by haversine distance
```

- **Throttling:** a lock enforces at most 1 request per second, and responses
  are cached for 1 hour, per OSM's usage policy.
- **Fields:** `_parse` reads address, phone, website, emergency and
  `healthcare:speciality` from OSM `extratags`.
- **Links:** `maps_link` gives Google Maps directions to the exact
  coordinates, and `osm_link` opens the OSM object.

---

# PART 3 - The Machine Learning Pipeline (`scripts/`)

Training dependencies live in `scripts/requirements-train.txt` (torch,
torchvision, onnx). The backend doesn't need them.

## 3.1 `prepare_ddxplus.py` - DDXPlus to features

It downloads the DDXPlus release with `--download`, or uses the files in
`datasets/ddxplus_raw/`. It maps the 223 coded evidences to readable binary
features; for example, multi-choice pain locations become body-region
features. It gives the 49 conditions friendly names and writes sparse
`train/validate/test.npz` files with age and sex to
`datasets/ddxplus_processed/`.

## 3.2 `build_extended_dataset.py` - +12 conditions

It adds Dengue, Malaria, Typhoid, Chikungunya, Migraine, Tension-Type
Headache, UTI, Gastroenteritis, Viral Hepatitis, Possible Diabetes,
Chickenpox and Measles.

- **Method:** like DDXPlus, it starts from a knowledge base of per-symptom
  frequencies (hand-authored from WHO, CDC and NHS sources) and samples about
  20k synthetic patients per condition.
- **Background rates:** new features get plausible rates in DDXPlus patients,
  so the model doesn't treat them as exclusive to the new conditions.
- **Hierarchy:** the feature hierarchy stays consistent; any pain location
  implies `pain`.
- **Output:** `datasets/carebot_processed/` with 61 conditions and 277
  features.

## 3.3 `train_deep_model.py` - the residual MLP (used by the API)

```python
class DiseaseMLP(nn.Module):
    # inp: Linear(277 + 10 -> 512)
    # 3 x [LayerNorm -> Linear(512, 1024) -> GELU(tanh) -> Dropout -> Linear(1024, 512)] + skip
    # norm: LayerNorm, out: Linear(512 -> 61)
```

- **Dynamic augmentation:** each epoch shows each patient with a new random
  1–8-symptom subset and a share of risk factors. 25% of rows stay complete.
- **Optional demographics:** age and sex are randomly hidden, behind their
  "known" flags.
- **Run settings:** 15 epochs, batch 2048, learning rate 2e-3, dropout 0.15.
- **Calibration:** temperature is fitted on validation data (T ≈ 1.10).
- **Comparison:** it scores the MLP and the logistic regression on identical
  test inputs.
- **`--save`:** writes `models/disease_mlp.npz` (weights) and
  `disease_mlp.json` (architecture, features, classes, age buckets,
  temperature and test results).

**Results (2–5 symptoms):** 78.8% top-1 / 93.8% top-3, or 79.8% / 94.3% with
age and sex. Logistic regression scores 78.1% / 93.4%.

## 3.4 `train_model.py` - logistic regression (fallback)

This is a multinomial `LogisticRegression`. Each training patient is also
added as two sparse copies (2–6 symptoms plus about 30% of risk factors). It
saves `disease_model.joblib`, `label_encoder.joblib`, `symptoms_list.json` and
`model_metrics.json`.

## 3.5 `build_symptom_likelihoods.py`

It computes the Laplace-smoothed `P(feature | condition)` from the training
patients and saves it to `models/symptom_likelihoods.npz`. Both the chatbot
and the fit warning use it, and its ordering must match `disease_mlp.json`.

## 3.6 Skin CNN: `prepare_scin.py`, `prepare_fitzpatrick.py`, `train_image_model.py`

- **`prepare_scin.py`:** downloads the SCIN metadata and keeps cases whose top
  dermatologist label weighs ≥ 0.5. It maps the labels to CareBot's classes
  and makes a case-level 70/15/15 split (`datasets/scin_processed/manifest.csv`).
- **`prepare_fitzpatrick.py`:** adds Fitzpatrick17k atlas photos to the
  **training set only**. Only the images that can still be downloaded are
  used, kept locally and never redistributed.
- **`train_image_model.py --select-backbone`:** compares EfficientNet-B0,
  ResNet-50 and ConvNeXt-Tiny with frozen-feature probes.
- **`train_image_model.py --backbone convnext_tiny --extra fitz17k --save`:**
  fully fine-tunes the network with skin-appropriate augmentation and early
  stopping. It calibrates temperature and exports `skin_cnn.onnx` plus
  `config.json` (classes, preprocessing and test metrics).

**Results:** 45.7% top-1 and 84.8% top-3 per case on 8 merged classes.

## 3.7 Evaluation scripts

- **`evaluate_chatbot.py`:** simulates 1,000 held-out patients who open with
  one symptom and answer truthfully (or noisily, with `--noise`).
  Information gain scores 85.9% top-1 / 95.8% top-3 after about 4.5
  questions, against 39.1% for random questions and 28.8% for no questions.
- **`evaluate_fit_check.py`:** measures the fit warning's false-alarm rate
  (1.0%) and its detection rate when the true condition is hidden (17.1%).

## 3.8 Earlier version

The first version (a 40-disease synthetic dataset with a RandomForest, and a
HAM10000 image path) has been removed from the project. It is still in git
history (commit `1c62290`).

---

# PART 4 - Frontend, File by File

## 4.0 Frontend structure

```
frontend/
  index.html  package.json  vite.config.js (port 5173)  tailwind.config.js
  src/
    main.jsx                 # bootstrap
    App.jsx                  # route map
    index.css                # Tailwind + reusable classes (.card, .btn-primary, .input-field)
    context/AuthContext.jsx  # global login state
    services/api.js          # all backend calls
    components/
      Navbar.jsx  ProtectedRoute.jsx  RiskBadge.jsx
      ConditionGuidance.jsx  # tabbed guidance per predicted condition
      FitWarning.jsx         # "symptoms don't fit" notice
      HospitalResults.jsx    # hospital search box + result cards
    pages/                   # 10 screens
```

## 4.1 `main.jsx` and `App.jsx`

`main.jsx` wraps `<App />` in `<BrowserRouter>` and `<AuthProvider>`.
`App.jsx` maps the routes:
- **Public:** `/`, `/login` and `/register`.
- **Protected** (wrapped in `<ProtectedRoute>`): `/predictor`, `/assistant`,
  `/image-detection`, `/dashboard`, `/reports`, `/hospitals` and `/settings`.

## 4.2 `context/AuthContext.jsx`

It holds the current user and exposes `login`, `register` and `logout`. The
token and user are stored in `localStorage` (`carebot_token`,
`carebot_user`). On startup it calls `/auth/me` to check that a saved token is
still valid.

## 4.3 `services/api.js` - the single door to the backend

```js
const api = axios.create({ baseURL: import.meta.env.VITE_API_URL || "http://localhost:8000" });
api.interceptors.request.use(cfg => { /* attach Bearer token */ });
api.interceptors.response.use(r => r, err => { /* on 401: clear storage, go to /login */ });

export const predictApi   = { symptoms: () => api.get("/symptoms"),
                              predict: (symptoms, extra = {}) => api.post("/predict", { symptoms, ...extra }) };
export const chatApi      = { send: (message, session_id) => api.post("/chat", { message, session_id }) };
export const hospitalsApi = { list: (location) => api.get("/hospitals", { params: location }),
                              forDisease: (disease, location, emergency) => api.get("/hospitals/for-disease", ...) };
// + authApi, imageApi, dashboardApi, historyApi, reportsApi
```

`location` is either `{ city }` or `{ lat, lon }`.

## 4.4 Components

- **`ProtectedRoute.jsx`:** shows "Loading" while the token is checked, then
  redirects to `/login` if there's no user.
- **`Navbar.jsx`:** shows the feature links and logout when logged in, and
  login / sign-up otherwise.
- **`RiskBadge.jsx`:** a green, amber or red pill for Low, Medium or High
  risk.
- **`ConditionGuidance.jsx`:** one tab per top-3 condition, each with an
  urgency banner (emergency, urgent, soon or self-care) and sections for what
  to do now, home remedies, what to avoid, when to see a doctor, emergency
  signs and typical course.
- **`FitWarning.jsx`:** an amber notice shown when the API returns
  `fit_warning`.
- **`HospitalResults.jsx`:** a city box plus a "use my location" button
  (browser geolocation). It renders hospital cards with distance, address,
  phone, website, an emergency badge, the matched department, Google Maps
  directions and OSM attribution. It has a `compact` mode for embedding in
  the Predictor.

## 4.5 The pages (10 screens)

- **`Home.jsx`:** the landing page with Framer Motion animation and feature
  cards.
- **`Login.jsx` / `Register.jsx`:** auth forms that redirect to the dashboard
  on success.
- **`Predictor.jsx`:**
  - a searchable chip selector over all 277 features, plus optional **age**
    and **sex** fields;
  - results with confidence bars, `RiskBadge`, `FitWarning` and
    `ConditionGuidance`;
  - a "Where to get care" section using `HospitalResults`, wired to
    `/hospitals/for-disease`. It sends `emergency` when the risk is High and
    remembers the city in `localStorage`.
- **`Assistant.jsx`:**
  - a chat window that keeps `session_id` across turns;
  - quick-reply buttons (Yes / No / Not sure / Show results now), a "question
    n of 8" progress indicator, and chips for confirmed and ruled-out
    symptoms;
  - the final result card with `ConditionGuidance` and `FitWarning`.
- **`ImageDetection.jsx`:** uploads a photo and shows the top 3 with
  confidence bars, the quality warning, the recommendation and the model
  note.
- **`Dashboard.jsx`:** Recharts bar chart (disease frequency), pie chart (risk
  breakdown) and line chart (confidence trend), plus KPI tiles and recent
  history.
- **`Reports.jsx`:** lists past predictions with "Generate Report" and
  generated reports with "Download" (fetched as a blob).
- **`HospitalLocator.jsx`:** a general search for hospitals near a city or
  your location, using `HospitalResults`.
- **`Settings.jsx`:** profile, about and disclaimer, and logout.

---

# PART 5 - Infrastructure

## 5.1 Docker

- **`backend/Dockerfile`:** `python:3.11-slim` that installs
  `requirements.txt` (including onnxruntime, without PyTorch), copies the
  code and runs Uvicorn on port 8000.
- **`frontend/Dockerfile`:** a two-stage build. Node runs `npm run build`, and
  nginx serves `dist/`.
- **`docker-compose.yml`:** runs both services (8000 and 5173→80). It mounts
  `models/`, `datasets/` and `database/`, so the trained artifacts are
  available in the container.

## 5.2 Requirements

| File | Contents |
|---|---|
| `backend/requirements.txt` | Runtime: FastAPI, SQLAlchemy, scikit-learn, NumPy, Pillow, onnxruntime... |
| `scripts/requirements-train.txt` | Training only: torch, torchvision, onnx (install with the PyTorch CPU index) |

## 5.3 Running locally

- **`start-carebot.bat`** (project root, plus a **CareBot** desktop
  shortcut) opens two console windows (backend on :8000, frontend on :5173),
  then opens the browser.
- **`.vscode/tasks.json`:** "Start CareBot" (Ctrl+Shift+B) runs both servers.
- **`.vscode/launch.json`:** debugs the backend with breakpoints.

---

# PART 6 - End-to-End Flows & Design Principles

## 6.1 Authentication flow

```
Register/Login  ->  backend hashes/verifies password (bcrypt) -> returns signed JWT
Browser stores the JWT in localStorage (AuthContext)
Every request   ->  api.js attaches "Authorization: Bearer <token>"
Backend         ->  get_current_user verifies the token -> allows or 401
401 response    ->  api.js clears storage and redirects to /login
```

## 6.2 Prediction flow

```
Predictor.jsx (symptoms + optional age/sex)
  -> POST /predict (predict.py)
    -> ml_service.predict_disease()  (NumPy MLP -> top 3)
       -> condition_detail() x3, _risk_level(), fit_warning()
    -> save PredictionHistory
  -> render ConditionGuidance + FitWarning
  -> GET /hospitals/for-disease  (hospital_service -> OpenStreetMap)
```

## 6.3 Chatbot flow

```
Assistant.jsx  "I have a fever and headache but no cough"
  -> POST /chat (chat.py loads ChatSession.state)
    -> chatbot_service.handle_message()
       extract: present [fever, pain_head], denied [cough]
       -> inquiry_service.posterior() -> best_question() -> should_stop()?
          no  -> reply "Question 1 of up to 8: ..." + quick replies
          yes -> final prediction (same shape as /predict) + history row
    -> save state + messages
```

## 6.4 Design principles

1. **Thin routers, thick services.** HTTP code is kept separate from the
   logic.
2. **Train heavy, serve light.** Models are trained in PyTorch and served with
   NumPy and ONNX Runtime.
3. **Measure everything.** Each model has held-out test results and each
   heuristic has an evaluation script.
4. **Fail safe.** The image service falls back to a labelled heuristic, the
   disease model falls back to logistic regression, and emergencies always
   escalate.
5. **Never invent data.** Hospital fields are shown only when OSM has them,
   and guidance comes from a curated knowledge base.
6. **Honest by design.** Disclaimers, quality warnings and the fit warning
   tell users when not to trust a result.

---

## Appendix - Key Numbers

| Fact | Value |
|---|---|
| Conditions | 61 (49 DDXPlus + 12 CareBot) |
| Features | 277 + optional age/sex |
| Training / test patients | 1,265,602 / 165,729 |
| Disease model | Residual MLP, 3 blocks × 512, 3.3 M params |
| Top-1 / top-3 (2–5 symptoms) | 78.8% / 93.8% |
| Chatbot (simulated) | 85.9% / 95.8% after ~4.5 questions |
| Fit warning | 1.0% false alarms / 17.1% detection |
| Skin CNN | ConvNeXt-Tiny, 8 classes, 45.7% / 84.8% per case |
| Backend endpoints | 14 routes across 8 routers (+ `/`, `/health`) |
| Database tables | 6 |
| Frontend pages / components | 10 / 6 |
| Specialties mapped | 17 |

*End of document.*
