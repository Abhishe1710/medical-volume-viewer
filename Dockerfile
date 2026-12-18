# Single-container image for Hugging Face Spaces (Docker SDK).
# Runs FastAPI on 127.0.0.1:8000 and the Next.js server on 0.0.0.0:7860.
# Local multi-service development still uses docker-compose.yml.

FROM node:24-bookworm-slim AS frontend
WORKDIR /build
RUN npm install --global pnpm@10.30.3
COPY frontend/package.json frontend/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile
COPY frontend/ ./
ENV NEXT_TELEMETRY_DISABLED=1
RUN pnpm build

FROM python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    NODE_ENV=production NEXT_TELEMETRY_DISABLED=1 \
    HOSTNAME=0.0.0.0 PORT=7860 API_ORIGIN=http://127.0.0.1:8000
COPY --from=frontend /usr/local/bin/node /usr/local/bin/node
# The Node binary links against libstdc++; install it so node runs in the slim Python image.
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --uid 1000 --create-home user
WORKDIR /home/user/app

COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY --chown=user backend/app backend/app
COPY --chown=user backend/scripts backend/scripts
COPY --chown=user --from=frontend /build/.next/standalone frontend/
COPY --chown=user --from=frontend /build/.next/static frontend/.next/static
COPY --chown=user start.sh .
RUN chmod +x start.sh && mkdir -p backend/data && chown user /home/user/app backend backend/data

USER user
RUN cd backend && python scripts/generate_sample_scan.py && python scripts/fetch_sample_mri.py

EXPOSE 7860
CMD ["./start.sh"]
