# PulmoScan server image (API + dashboard).  Build from the repository root:
#   docker build -f excp_assignments/system/deploy/Dockerfile -t pulmoscan:0.1 .
#   docker run -d --name pulmoscan -p 5000:5000 -v pulmoscan-data:/data pulmoscan:0.1
# NOTE: written for Task 19 but NOT built in the author's environment (no Docker installed there); the same steps were
# verified without Docker by deploy/smoke_test.py.

FROM node:20-alpine AS ui
WORKDIR /ui
COPY respiratory-dashboard/frontend/package.json respiratory-dashboard/frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY respiratory-dashboard/frontend/ ./
RUN npm run build

FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PULMOSCAN_DATA_DIR=/data PULMOSCAN_HOST=0.0.0.0 PULMOSCAN_PORT=5000 MPLCONFIGDIR=/tmp/mpl
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app/backend
COPY excp_assignments/system/deploy/requirements-server.txt /tmp/requirements-server.txt
RUN pip install --no-cache-dir -r /tmp/requirements-server.txt
COPY respiratory-dashboard/backend/ /app/backend/
COPY excp_assignments/system/deploy/run_server.py /app/run_server.py
COPY --from=ui /ui/dist /app/frontend_dist
# optional: trained weights are mounted/copied to /app/backend/highres_best.keras (and tensorflow installed)
RUN useradd --create-home --uid 10001 pulmo && mkdir -p /data /app/backend/uploads && chown -R pulmo /data /app/backend/uploads
USER pulmo
VOLUME /data
EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:5000/api/health', timeout=4)"
CMD ["python", "/app/run_server.py"]
