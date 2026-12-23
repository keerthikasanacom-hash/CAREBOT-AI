# Free public demo: Vercel + Render + Neon

Deploy only as an educational demo. Do not collect real patient details or
upload personal medical images. The app has not been clinically validated.
No paid services or persistent disks are required; free-tier quotas and
cold starts apply. Do not add a payment method just to deploy this demo.

1. In Neon, create a free PostgreSQL project. Obtain its connection string
   with TLS (`sslmode=require`). Keep it secret. The backend uses psycopg 3;
   it normalizes standard `postgresql://` URLs automatically.
2. On Render, create a free Docker web service from the GitHub repository using
   the root `Dockerfile`, or deploy `render.yaml` as a Blueprint. Set
   `CAREBOT_ENV=production`, a generated random
   `SECRET_KEY` (at least 32 characters), and the Neon `DATABASE_URL` secret.
   Set `FRONTEND_ORIGIN` to the actual Vercel HTTPS origin (temporarily use
   a placeholder until the frontend URL is available). Set the health check
   to `/health`. The service builds the existing trained model and validates
   its checksum, fetching the public LFS object only if necessary.
3. On Vercel Hobby, import the same GitHub repository. Set Root Directory
   to `frontend`, Framework to Vite, `VITE_API_URL` to the actual Render HTTPS
   URL (without trailing slash). Deploy. The
   `frontend/vercel.json` rewrite enables React Router direct navigation.
4. Set Render's `FRONTEND_ORIGIN` to the actual Vercel URL and redeploy.
   Confirm `/health` succeeds, the browser loads the frontend, and a fictional
   account with a valid email address can register, predict, chat and access its reports.
   Test rejected synthetic image inputs; never upload private medical photos.

### Free-tier caveats

Render's 512 MB RAM limit is tight. The model uses serialized inference,
single-threaded CPU execution and sequential mirrored-view inference. The
Windows memory measurements are not guarantees about Linux cloud usage.
Neon preserves database records during Render restarts and idle suspension;
do not migrate any local accounts or patient data into the demo. Never commit
the PostgreSQL connection URL or JWT key to the repository.

For clinical or production use this application needs independent validation,
privacy and retention policies, secure authentication/rate limits, clinician
review, monitoring and an appropriate security assessment.
