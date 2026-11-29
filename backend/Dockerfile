
FROM python:3.11-slim

WORKDIR /app

# OpenCV and image processing require Linux runtime libraries.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    git libgl1 libglib2.0-0 libgomp1 && \
    rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir -r /app/requirements.txt

RUN pip install --no-cache-dir "git+https://github.com/ultralytics/CLIP.git@7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40"

COPY scripts/download_models.py /app/scripts/download_models.py
RUN python /app/scripts/download_models.py

COPY backend /app/backend

RUN mkdir -p /app/backend/data /app/backend/uploads /app/models

EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
