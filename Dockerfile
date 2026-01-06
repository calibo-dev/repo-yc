#  Use lightweight Python base image
FROM python:3.12-slim

#  Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV port=8002

#  Set work directory
WORKDIR /app

#  Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

#  Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

#  Copy app files
COPY . .

#  Expose FastAPI port
EXPOSE ${port}

#  Run FastAPI with uvicorn
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${port}"]
