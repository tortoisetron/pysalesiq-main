FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Minimal runtime deps only
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps
COPY requirements.base.txt .
RUN pip install --no-cache-dir -r requirements.base.txt

# Force CPU-only torch to save 5GB+ space
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.rag.txt .
RUN pip install --no-cache-dir -r requirements.rag.txt

# Pre-download embedding model
COPY download_model.py .
RUN python download_model.py

# Clean cache
RUN rm -rf /root/.cache/pip

# Copy app
COPY . .

EXPOSE 8080

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
