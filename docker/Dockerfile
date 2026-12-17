# MW6: the Streamlit interface (RT4). The API it calls is built from the repository's Dockerfile
# (see docker-compose.yml); this image only needs Streamlit and the saved dev answers it can show offline.
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY docker/requirements-ui.txt .
RUN pip install -r requirements-ui.txt
COPY ui/ ui/
COPY results/ga1_dev_mini.jsonl results/ga1_dev_mini_evidence.jsonl results/ga2_dev_scores.csv results/
EXPOSE 8501
CMD ["streamlit", "run", "ui/app.py", "--server.port", "8501", "--server.address", "0.0.0.0"]
