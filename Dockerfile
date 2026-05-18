FROM python:3.11-slim

# Set environment variables & silence common AI infrastructure warnings
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/model_cache \
    TOKENIZERS_PARALLELISM=false \
    CHROMA_TELEMETRY__OPTOUT=True \
    ANONYMIZED_TELEMETRY=False

WORKDIR /app

# Crucial Fix: Add python3-dev and g++ alongside build-essential
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3-dev \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Upgrade pip and install packages
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Pre-download the embedding model
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy application assets
COPY main.py .
COPY supply_chain_history.csv .
COPY suppliers.csv .
COPY materials.csv .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]