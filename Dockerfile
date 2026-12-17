# NexGen web app: docker build -t nexgen . && docker run -p 7860:7860 -e GEMINI_API_KEY=... nexgen
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HOME=/app/.hf PORT=7860
RUN useradd -m -u 1000 user
WORKDIR /app
COPY requirements-web.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-web.txt
COPY --chown=user . .
ARG NEXGEN_RERANKER_URL=""
RUN python scripts/prepare.py && mkdir -p data/uploads && chown -R user /app
# The models are built in, so the server never calls Hugging Face at start (a shared cloud IP gets HTTP 429)
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
USER user
EXPOSE 7860
CMD uvicorn api.main:app --host 0.0.0.0 --port ${PORT}
