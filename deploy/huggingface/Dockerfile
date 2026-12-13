# A Hugging Face Space (Docker) that builds NexGen straight from GitHub.
# Space settings: add the secret GEMINI_API_KEY. Optional variables: APP_PASSWORD, NEXGEN_DAILY_LIMIT, NEXGEN_RATE.
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HOME=/app/.hf PORT=7860
RUN useradd -m -u 1000 user
WORKDIR /app
ARG REPO=https://github.com/lujainmurad/nexgen
ARG BRANCH=v2-full-system
RUN git clone --depth 1 -b ${BRANCH} ${REPO} . && rm -rf .git notebooks results figures
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-web.txt
ARG NEXGEN_RERANKER_URL=""
RUN python scripts/prepare.py && mkdir -p data/uploads && chown -R user /app
USER user
EXPOSE 7860
CMD uvicorn api.main:app --host 0.0.0.0 --port ${PORT}
