FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONPATH=/app/src:/app
COPY requirements-serve.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements-serve.txt
COPY src/ src/
COPY api/ api/
COPY ui/ ui/
EXPOSE 8000 8501
