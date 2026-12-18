FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && groupadd --gid 10001 viewer && useradd --uid 10001 --gid viewer viewer
COPY app ./app
COPY scripts ./scripts
RUN mkdir -p /app/data && chown viewer:viewer /app/data
USER viewer
RUN python scripts/generate_sample_scan.py
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
