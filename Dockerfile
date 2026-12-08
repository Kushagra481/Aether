# Aether model server: TGNN cascade predictor + IIM + Isolation Forest fire alerts,
# with the Rerun 3D cascade viewer served at /viewer. Train first so ./artifacts exists:
#   python -m aether_deploy.train --gdis <gdis.csv> --sensors <sensor_data.xlsx> --out artifacts

# Rerun web viewer assets (JS + wasm), same version as rerun-sdk in requirements.txt
FROM node:20-slim AS webviewer
WORKDIR /wv
RUN npm pack @rerun-io/web-viewer@0.45.0 && tar xzf rerun-io-web-viewer-0.45.0.tgz

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    AETHER_ARTIFACTS=/app/artifacts \
    AETHER_WEB_VIEWER_DIR=/app/web-viewer \
    AETHER_RRD_CACHE=/app/rrd_cache \
    PORT=8000
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --from=webviewer /wv/package/ /app/web-viewer/
COPY aether_deploy/ aether_deploy/
COPY artifacts/ artifacts/
# Pre-render the default 3D recording so /viewer opens instantly
RUN python -c "from aether_deploy.service import rrd_file; print(rrd_file())" && chown -R user /app/rrd_cache

USER user
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health')"
CMD ["sh", "-c", "exec uvicorn aether_deploy.service:app --host 0.0.0.0 --port ${PORT}"]
