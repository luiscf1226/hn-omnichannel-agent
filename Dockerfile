FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DATA_DIR=/data
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
ARG EXTRAS=""
RUN pip install -e ".${EXTRAS}"

COPY tenants ./tenants
COPY fixtures ./fixtures
COPY evals ./evals

RUN useradd --create-home --uid 10001 agent && mkdir -p /data && chown agent /data
USER agent
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"

CMD ["python", "-m", "hn_agent.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
