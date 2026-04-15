FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ && rm -rf /var/lib/apt/lists/*

# Copy requirements first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Create directories
RUN mkdir -p data/cache saved_models logs reports

EXPOSE 5000

ENV FLASK_DEBUG=false
ENV PYTHONUNBUFFERED=1

CMD ["python", "main.py", "web"]
