FROM python:3.12-slim

WORKDIR /app

COPY apps/api /app
RUN pip install --no-cache-dir .

ENV PYTHONUNBUFFERED=1
ENV ATTN_DATABASE_URL=postgresql+asyncpg://attention_atlas:attention_atlas@postgres:5432/attention_atlas
ENV ATTN_TRACE_DIR=/app/data/traces

CMD ["uvicorn", "attention_atlas.main:app", "--host", "0.0.0.0", "--port", "8000"]
