FROM python:3.12-slim-bookworm
# Inkscape (with libcdr) converts CorelDRAW CDR files to PDF on the server
RUN apt-get update && apt-get install -y --no-install-recommends inkscape fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/ ./app/
WORKDIR /srv/app
ENV PYTHONUNBUFFERED=1 JOBS_DIR=/tmp/productcut_jobs KEEP_SECONDS=3600
CMD gunicorn server:app --bind 0.0.0.0:${PORT:-8000} --workers 1 --threads 8 --timeout 600
