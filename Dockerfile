FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
# The mirror is mounted from the host and may belong to another user
RUN git config --system --add safe.directory '*'

WORKDIR /app
COPY pyproject.toml requirements.lock ./
COPY app ./app
RUN pip install --no-cache-dir -c requirements.lock .

RUN useradd --create-home --uid 10001 bot
USER bot

EXPOSE 8000
