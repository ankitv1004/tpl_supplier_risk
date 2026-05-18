FROM python:3.11-slim

# Set environment variables & silence common AI architecture warnings
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/model_cache \
    TOKENIZERS_PARALLELISM=false \
    CHROMA_TELEMETRY__OPTOUT=True \
    ANONYMIZED_TELEMETRY=False

WORKDIR /app

# Install compilation tools plus cmake (sometimes required for chromadb's underlying C++ tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3-dev \
    g++ \
    cmake \
    && rm -rf /var/lib/apt/lists/*

# Step 1: Upgrade pip to the latest stable version
RUN pip install --no-cache-dir --upgrade pip

# Step 2: CRITICAL - Pre-install the lightweight, CPU-only version of PyTorch.
# This prevents the 1GB+ GPU version from being pulled, saving your build from crashing due to low RAM.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Step 3: Copy the rest of your requirements and install them
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Step 4: Pre-download the text embedding model during build time
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy application assets
COPY main.py .
COPY supply_chain_history.csv .
COPY suppliers.csv .
COPY materials.csv .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]