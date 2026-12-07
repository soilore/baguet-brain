FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BAGUET_BRAIN_HOME=/data/cartridges

RUN useradd --create-home --uid 10001 baguet && \
    mkdir -p /data/cartridges && \
    chown -R baguet:baguet /data

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir ".[all]"

USER baguet
EXPOSE 8787

ENTRYPOINT ["baguet-brain"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8787", "--dir", "/data/cartridges"]
