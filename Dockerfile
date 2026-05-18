# Use an official, stable, and lightweight Python base image
FROM python:3.11-slim

# Set environment variables
# PYTHONDONTWRITEBYTECODE: Prevents Python from writing .pyc files
# PYTHONUNBUFFERED: Ensures logs are flushed straight to the terminal
# HF_HOME: Directs Hugging Face models to a specific cache directory
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/model_cache

# Set the working directory inside the container
WORKDIR /app

# Install system dependencies
# build-essential is included because chromadb occasionally needs to compile native extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file first to leverage Docker layer caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Optimization: Pre-download the embedding model during build time
# This stops the container from stalling on its first startup while fetching the ~120MB model
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy your application code (main.py) and required CSV data files into the container
COPY main.py .
COPY supply_chain_history.csv .
COPY suppliers.csv .
COPY materials.csv .

# Expose the default FastAPI port
EXPOSE 8000

# Start the FastAPI application using Uvicorn (targeting main.py and the app instance)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]