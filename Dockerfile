FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Hugging Face Spaces runs containers as a non-root user (uid 1000); the app writes
# its SQLite database and model registry, so that user must own the app folder.
RUN useradd -m -u 1000 user && chown user /app
COPY --chown=user . .
USER user

# Many hosts (Hugging Face Spaces, Render, Fly.io) expect the app on one port.
EXPOSE 7860

# Web app (default). For the REST API instead:
#   docker run -p 8000:8000 <image> uvicorn api:app --host 0.0.0.0 --port 8000
CMD ["python", "app.py"]
