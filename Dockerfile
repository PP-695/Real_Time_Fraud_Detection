# One image definition for every Python service. docker-compose.yml picks the
# service with two build args, e.g. SERVICE=ml_service SCRIPT=ml_inference_service.py.
# Build context is the repo root so the shared common/ package can be copied in.
FROM python:3.10-slim

ARG SERVICE
ARG SCRIPT
ENV PYTHONUNBUFFERED=1 \
    SCRIPT=${SCRIPT}

WORKDIR /app

COPY ${SERVICE}/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY common/ ./common/
COPY ${SERVICE}/${SCRIPT} .

# exec: python becomes PID 1 and receives docker stop's SIGTERM directly.
CMD ["sh", "-c", "exec python \"$SCRIPT\""]
