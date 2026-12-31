# Additional terms under AGPL-3.0 section 7: see NOTICE
FROM python:3.12-slim AS native-builder
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cargo && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
COPY cpp ./cpp
RUN pip install --no-cache-dir "pybind11>=2.12" setuptools wheel \
    && pip wheel --no-build-isolation --no-cache-dir --no-deps --wheel-dir /wheels ./cpp
COPY rust/qs_core/Cargo.toml rust/qs_core/Cargo.lock rust/qs_core/pyproject.toml ./qs_core/
COPY rust/qs_core/src ./qs_core/src
RUN pip wheel --no-cache-dir --no-deps --wheel-dir /wheels ./qs_core

FROM python:3.12-slim
# Security: install the Debian security updates published since the base
# image was built (the image is rebuilt less often than fixes land).
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*
# Security: run as non-root, no new privileges
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /sbin/nologin app
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY --from=native-builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/qs_fast-*.whl /wheels/qs_core-*.whl && rm -rf /wheels
COPY backend ./backend
COPY frontend ./frontend
# The licence travels with every copy of the image (AGPL-3.0-only).
COPY LICENSE NOTICE ./
# Ensure app user owns only what it needs; root owns the rest (read-only at runtime)
RUN chown -R app:app /app
# Dataset blobs (DATASET_ROOT). A named volume mounted here starts as a copy
# of this directory, so it is created owned by app and stays writable.
RUN mkdir -p /data/datasets && chown app:app /data/datasets
ENV DATASET_ROOT=/data/datasets
# The commit this image is built from, which strategy validation manifests
# record (CI and docker-compose.production.yml pass it; unset, it is empty
# and manifests record no commit). Last, so a new commit reuses every layer above.
ARG QS_CODE_COMMIT=
ENV QS_CODE_COMMIT=${QS_CODE_COMMIT}
EXPOSE 8000
USER app
# FORWARDED_ALLOW_IPS controls which immediate peers' X-Forwarded-For/X-Real-IP
# headers gunicorn/uvicorn will trust to derive request.client.host (used for
# login-lockout keys and IP-based rate limiting). Defaults to loopback-only so
# a bare `docker run` of this image never trusts a spoofable header; deployments
# that sit behind a reverse proxy (see docker-compose.production.yml) must set
# this explicitly to the proxy's address/CIDR.
CMD ["sh", "-c", "exec gunicorn backend.main:app -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000 --workers ${WEB_CONCURRENCY:-2} --forwarded-allow-ips \"${FORWARDED_ALLOW_IPS:-127.0.0.1}\" --access-logfile - --error-logfile -"]
