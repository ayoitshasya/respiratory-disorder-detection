"""
run_server.py - one process serves the PulmoScan REST API and the built dashboard (single-origin deployment).

    python run_server.py                    # http://localhost:5000
    set PULMOSCAN_PORT=8080 & python run_server.py

Configuration comes from environment variables (see config.example.env) or from a config.env file next to this script.
Uses waitress (pure Python, runs on Windows and Linux) when installed, otherwise Flask's development server.
Run `npm run build` in respiratory-dashboard/frontend once so that dist/ exists.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load_env_file(path):
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if "=" in line:
                k, v = (s.strip() for s in line.split("=", 1))
                if v and k not in os.environ:
                    os.environ[k] = v


load_env_file(os.path.join(HERE, "config.env"))

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
BACKEND = os.environ.get("PULMOSCAN_BACKEND_DIR") or ("/app/backend" if os.path.isdir("/app/backend") else os.path.join(ROOT, "respiratory-dashboard", "backend"))
DIST = os.environ.get("PULMOSCAN_FRONTEND_DIST") or ("/app/frontend_dist" if os.path.isdir("/app/frontend_dist") else os.path.join(ROOT, "respiratory-dashboard", "frontend", "dist"))
HOST = os.environ.get("PULMOSCAN_HOST", "0.0.0.0")
PORT = int(os.environ.get("PULMOSCAN_PORT", "5000"))
os.environ.setdefault("PULMOSCAN_DATA_DIR", os.path.join(HERE, "data"))

if not os.path.isdir(BACKEND):
    sys.exit(f"backend directory not found: {BACKEND}")
sys.path.insert(0, BACKEND)
os.chdir(BACKEND)                     # app.py looks for highres_best.keras and uploads/ relative to the working directory

from flask import abort, send_from_directory   # noqa: E402
from app import app                            # noqa: E402  (registers /api/predict, /api/visualize, /api/health and /api/sessions...)

if os.path.isfile(os.path.join(DIST, "index.html")):
    @app.route("/", defaults={"path": ""})
    @app.route("/<path:path>")
    def dashboard(path):
        """Serve the React build; unknown non-API paths fall back to index.html."""
        if path.startswith("api/"):
            abort(404)
        if path and os.path.isfile(os.path.join(DIST, path)):
            return send_from_directory(DIST, path)
        return send_from_directory(DIST, "index.html")
else:
    print(f"[warn] {DIST}/index.html not found - API only. Run `npm run build` in respiratory-dashboard/frontend.")

if __name__ == "__main__":
    print(f"PulmoScan server on http://{'localhost' if HOST == '0.0.0.0' else HOST}:{PORT}   data: {os.environ['PULMOSCAN_DATA_DIR']}   dashboard: {DIST}", flush=True)
    try:
        from waitress import serve
        serve(app, host=HOST, port=PORT, threads=6, max_request_body_size=16 * 1024 * 1024)
    except ImportError:
        print("[warn] waitress not installed: using the Flask development server (fine for a demo, not for production)")
        app.run(host=HOST, port=PORT, threaded=True, debug=False)
