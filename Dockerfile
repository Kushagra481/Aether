# Aether model server: TGNN cascade predictor + IIM + Isolation Forest fire alerts,
# plus Rerun 3D cascade recordings. Train first so ./artifacts exists:
#   python -m aether_deploy.train --gdis <gdis.csv> --sensors <sensor_data.xlsx> --out artifacts
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 AETHER_ARTIFACTS=/app/artifacts
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY aether_deploy/ aether_deploy/
COPY artifacts/ artifacts/

EXPOSE 8000 9090 9876
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "aether_deploy.service:app", "--host", "0.0.0.0", "--port", "8000"]
