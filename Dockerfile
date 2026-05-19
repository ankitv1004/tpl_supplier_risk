FROM python:3.11-slim

# Prevent Python from writing pyc files and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# CRITICAL FIX: Install build-essential to provide the 'cc' linker 
# required to compile the duckduckgo-search dependencies.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy the lightweight main.py application and CSV data assets
COPY main.py .
COPY supply_chain_history.csv .
COPY suppliers.csv .
COPY materials.csv .

# Expose the port FastAPI runs on
EXPOSE 7860

# Start the application using Uvicorn
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]