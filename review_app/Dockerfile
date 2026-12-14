FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 PORT=8000 DATASET_DIR=/data

WORKDIR /app
COPY rules.py ./
COPY docs/transcription_guidelines.md ./docs/
COPY review_app/server.py ./
COPY review_app/static ./static

EXPOSE 8000
CMD ["python", "server.py"]
