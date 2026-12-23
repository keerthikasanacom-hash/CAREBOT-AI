FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /carebot
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt
COPY backend/app backend/app
COPY models models
COPY datasets/disease_info.json datasets/disease_info.json
COPY scripts/ensure_image_model.py scripts/ensure_image_model.py
RUN python scripts/ensure_image_model.py
RUN mkdir -p database && chmod 755 database
WORKDIR /carebot/backend
EXPOSE 10000
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1 --limit-concurrency 12"]
