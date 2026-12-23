# CareBot AI — API Reference

Base URL (dev): `http://localhost:8000`
Interactive docs: `http://localhost:8000/docs` (Swagger) or `/redoc`

All endpoints except `/`, `/health`, `/symptoms`, `/auth/register` and
`/auth/login` require an `Authorization: Bearer <token>` header. Request and
response shapes are defined in `backend/app/schemas/schemas.py`.

## Health

| Method | Path | Description |
|---|---|---|
| GET | `/` | Service name, status and a link to `/docs`. |
| GET | `/health` | `{"status": "ok"}` |

## Auth

| Method | Path | Description |
|---|---|---|
| POST | `/auth/register` | Body: `{full_name, email, password}` (password ≥ 6 chars). Returns `{access_token, token_type, user}`. |
| POST | `/auth/login` | Body: `{email, password}`. Returns `{access_token, token_type, user}`. |
| GET | `/auth/me` | The current authenticated user. |

## Disease Prediction

| Method | Path | Description |
|---|---|---|
| GET | `/symptoms` | `{symptoms: [...]}`: the 277 symptom / risk-factor identifiers the model accepts (e.g. `fever`, `pain_chest`, `lives_in_malaria_dengue_area`). |
| POST | `/predict` | Body: `{symptoms: ["fever", "cough"], age?: 0-120, sex?: "male"\|"female"}`. Returns a `PredictResponse` and saves the result to prediction history. |

`PredictResponse`:

| Field | Meaning |
|---|---|
| `predictions` | Top 3 `{disease, confidence}` (confidence in %) out of 61 conditions. |
| `top_prediction` | Name of the most likely condition. |
| `risk_level` | `Low` / `Medium` / `High`. This starts from the top condition's severity and is raised to High when any High-severity condition in the top 3 is at least 25% likely. |
| `description`, `precautions`, `home_remedies`, `recommended_specialty` | Guidance for the top condition. |
| `condition_details` | Full guidance for each of the top 3: `urgency` (`emergency` / `urgent` / `soon` / `self_care`), `typical_course`, `do_now`, `home_remedies`, `avoid`, `see_doctor_if`, `emergency_signs`, `specialty`, `severity`. |
| `fit_warning` | Set when the reported symptoms are unusual for all three conditions. When it appears, the illness may be one CareBot does not know. Otherwise `null`. |
| `disclaimer` | A fixed "not a medical diagnosis" notice. |

## AI Chatbot

| Method | Path | Description |
|---|---|---|
| POST | `/chat` | Body: `{message, session_id?}`. Advances one turn of the symptom-check conversation. Omit `session_id` to start a new conversation. |

`ChatResponse`:

| Field | Meaning |
|---|---|
| `session_id` | Send it back on the next turn. Conversation state is stored server-side. |
| `reply` | The assistant's message. |
| `extracted_symptoms` / `ruled_out_symptoms` | Symptoms confirmed or denied so far. |
| `follow_up_question` | The next yes/no question, or `null`. |
| `quick_replies` | e.g. `["Yes", "No", "Not sure", "Show results now"]` or `["Start a new check"]`. |
| `questions_asked` / `max_questions` | Progress through the follow-up questions (max 8). |
| `prediction` | A `PredictResponse` once the check ends. Otherwise `null`. Each conversation saves one history entry, and that entry is updated if the user adds symptoms afterwards. |

Sending `"Start a new check"` (or `restart` / `reset`) clears the session.

## Image Detection

| Method | Path | Description |
|---|---|---|
| POST | `/image-detect` | Multipart form upload, field `file` (JPEG/PNG/WEBP, max 10 MB). Classifies a skin photo with the ConvNeXt-Tiny CNN (`models/image_model/skin_cnn.onnx`). |

`ImageDetectResponse`: `predicted_class`, `confidence` (%), `predictions`
(top 3 `{label, confidence}` out of 8 classes), `recommendation`,
`quality_warning`, `is_placeholder_model` (false for trained model responses)
and `note`. Unsuitable or low-confidence images return HTTP 422; the absence
or failure of the trained CNN returns HTTP 503. Images and results are not
permanently saved. See [Safety and testing](SAFETY_AND_TESTING.md).

## Dashboard / History / Reports

| Method | Path | Description |
|---|---|---|
| GET | `/dashboard` | Totals, disease frequency, risk breakdown, confidence trend and recent predictions. |
| GET | `/history?limit=50` | Prediction history for the current user, newest first. |
| GET | `/reports` | List generated reports. |
| POST | `/reports/generate/{prediction_id}` | Generate a plain-text report from a past prediction. |
| GET | `/reports/{report_id}/download` | Download a report as a `.txt` file. |

## Hospital Locator

Real hospitals and clinics from OpenStreetMap (Nominatim). No API key is
needed. Pass **either** `city` **or** `lat` + `lon`.

| Method | Path | Description |
|---|---|---|
| GET | `/hospitals?city=Pune` | Hospitals and clinics near a city or area, nearest first. |
| GET | `/hospitals?lat=18.52&lon=73.85` | The same search, near coordinates (e.g. from the browser's location). |
| GET | `/hospitals/for-disease?disease=Acute%20Sinusitis&city=Pune&emergency=false` | Facilities ranked for the specialty the condition needs (e.g. ENT). High-severity conditions, or `emergency=true`, list facilities with an emergency department first. |

`HospitalSearchResponse`: `location`, `specialty`, `emergency`, `attribution`,
and `hospitals[]` with `name`, `type`, `address`, `phone`, `website`,
`emergency`, `distance_km`, `latitude`, `longitude`, `maps_link` (Google Maps
directions), `osm_link` and `department` (set when the facility matches the
specialty). Optional fields are `null` when OpenStreetMap has no data for
them. CareBot never invents them.
