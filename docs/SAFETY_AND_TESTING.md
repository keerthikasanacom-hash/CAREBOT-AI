# Safety, model limitations and regression tests

CareBot is an educational prototype, not a medical diagnostic or triage device.
The probability estimates are conditional on the model's limited condition list.
The reported metrics use simulated symptom records and skin-image test sets;
they are not measured real-world diagnostic accuracy.

## Assessment behavior

- Unrecognized symptom inputs return `Unknown` risk and no predictions; these
  attempts are not saved as predictions.
- Selected red-flag features defer the symptom prediction and display emergency
  guidance. The chatbot also retains an emergency state until a new check.
  This is a conservative heuristic, not a validated emergency triage system;
  it can miss emergencies and must not be relied upon to rule them out.
- A later explicit denial of a symptom replaces an earlier confirmation.
- Invalid, unsuitable or low-confidence images return 422. An unavailable
  trained CNN returns 503; no color-based heuristic diagnosis is substituted.
  Image quality checks are experimental and may perform differently across
  skin tones, lighting, cameras and conditions.
- New image inputs and image results are not permanently saved. Previously
  saved photos are not automatically removed by this change.

## Configuration

Generate a persistent signing key locally:

```sh
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Set `SECRET_KEY` privately in `backend/.env` or the deployment environment.
For Docker Compose, use an untracked root `.env` or export the environment
variables before starting Compose. Never commit a real signing key.
Set `CAREBOT_ENV=production` to require a configured key of at least 32
characters. Development can use an automatically generated temporary key;
tokens issued with that key are invalid after restart and it is not suitable
for multi-worker deployments.

Before a public deployment, implement independent clinical validation,
authentication rate limiting, HTTPS, a documented consent and retention policy,
account/data deletion, secure backups and an independent security review.

## Regression tests

From the project root with backend dependencies installed:

```sh
cd backend
python -m unittest discover -s tests -v
```

The tests use synthetic text/images and existing model artifacts; no patient
records are required. The frontend can be checked with `npm run build` in
`frontend/`. Reproducing model evaluation requires downloading and preparing
the dataset arrays described in the training documentation.
