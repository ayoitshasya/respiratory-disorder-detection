"""Task 20 / Task 31 - zip of the project files with SHA-256 manifest.

    python package_files.py proto  -> Task20_Prototype_Project_Files.zip   (backend app.py as it was at the prototype review, new upload tests left out)
    python package_files.py final  -> Task31_Final_Project_Files.zip       (current state)
Excluded: node_modules, caches, virtual environments, uploads, compiled test binaries, the Word/PDF/video deliverables (submitted separately)."""
import hashlib
import os
import sys
import time
import zipfile

ROOT = r"D:\respiratory-disorder-detection-main"
EX = ROOT + r"\excp_assignments"
which = sys.argv[1]
SKIP_DIRS = {"node_modules", "__pycache__", ".venv", "uploads", ".git", "video_raw", "build", ".vscode"}
SKIP_EXT = {".docx", ".pdf", ".mp4", ".pptx", ".pyc"}
KEEP_PDF_IN = ("design_files",)
out = EX + (r"\Task20_Prototype_Project_Files.zip" if which == "proto" else r"\Task31_Final_Project_Files.zip")
LATER = ("t21", "t22", "t23", "t24", "t25", "t26", "t28", "t29", "t30", "t31", "t_videos", "vid_lib", "t2031", "package_files", "refs.py", "ieee_lib", "fig22", "fig23", "fig24", "t20_31_common")
PROTO_APP = r"D:\pulmoscan_tools\tmp\app_prototype_state.py"

README_PROTO = f"""PulmoScan - project files as they stood at the prototype review (24 October 2026)

backend/app.py in this archive is the PROTOTYPE version (before the Task 31 fixes). Evidence of its defects: logs/t20/ and logs/t21/t21_api_*_prototype.*.
system/deploy/smoke_test.py is the current version: its checks 11-13 (invalid input) FAIL against this app.py - that is the point.
backend/tests/test_upload_validation.py is left out because it tests the corrected behaviour.
Run: see excp_assignments/system/README.md.  Known limits: no hardware, random-weight model, simulated device.
"""
README_FINAL = f"""PulmoScan - complete final project files (24 October 2026)

What is in here: ML code (scripts/, src/, pytorch_models/, failed_experiments_sem7/, tests/, configs/), the dashboard (respiratory-dashboard/: Flask backend with session store, React frontend incl. Sessions view, built dist/),
excp_assignments/system/ (firmware core in C + ESP-IDF hardware layer, device simulator, PCB generator and KiCad file, casing CAD, deployment package),
excp_assignments/design_files, assets, logs (raw measurement data of Tasks 14-22, 31) and source/ (every script that produced a figure, table or number).
Not included: node_modules, caches, the Word/PDF/video deliverables (submitted separately), and the datasets (ICBHI is public; features are on the ML members' Drive).

Quick check on a PC (Python 3.11+):
  cd excp_assignments/system/deploy && python smoke_test.py        -> 15 checks, ALL CHECKS PASSED
  cd respiratory-dashboard/backend && python -m unittest discover -s tests   -> 20 tests OK (1 skipped until firmware/host/build_host.py has been run)
  cd excp_assignments/system/firmware/host && python build_host.py --run    -> 46 checks (needs a C compiler; pip install ziglang)
Start the dashboard: excp_assignments/system/deploy/start_server.ps1 (Windows) or start_server.sh -> http://localhost:5000

Limits: the board and casing are not built; the model weights are random; no held-out test score; the ESP-IDF hardware layer and the Docker image were never built. See Task 28 report, section 8.2.
"""


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


files = []
for base in ("README.md", "requirements.txt", "configs", "scripts", "src", "pytorch_models", "failed_experiments_sem7", "tests", "data", "respiratory-dashboard", "excp_assignments"):
    p = os.path.join(ROOT, base)
    if os.path.isfile(p):
        files.append(p)
        continue
    for dp, dn, fn in os.walk(p):
        dn[:] = [d for d in dn if d not in SKIP_DIRS and not (d == "data" and "deploy" in dp)]
        for f in fn:
            full = os.path.join(dp, f)
            rel = os.path.relpath(full, ROOT)
            ext = os.path.splitext(f)[1].lower()
            if ext in SKIP_EXT and not (ext == ".pdf" and any(k in rel for k in KEEP_PDF_IN)):
                continue
            if rel.startswith("excp_assignments" + os.sep) and os.sep not in rel[len("excp_assignments") + 1:]:
                continue          # top-level deliverables (docx/pdf/xlsx/mp4/zip/txt) are submitted separately
            if f.endswith(".zip") and "Task" in f:
                continue
            if which == "proto" and rel.endswith(os.path.join("tests", "test_upload_validation.py")):
                continue
            if which == "proto" and any(k in rel for k in LATER):
                continue
            files.append(full)
manifest = []
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for full in sorted(files):
        rel = os.path.relpath(full, ROOT)
        src = full
        if which == "proto" and rel.replace("\\", "/") == "respiratory-dashboard/backend/app.py":
            src = PROTO_APP
        z.write(src, "PulmoScan/" + rel.replace("\\", "/"))
        manifest.append(f"{sha(src)}  {rel.replace(chr(92), '/')}")
    z.writestr("PulmoScan/MANIFEST.sha256", "\n".join(manifest) + "\n")
    z.writestr("PulmoScan/README_PACKAGE.txt", README_PROTO if which == "proto" else README_FINAL)
print(out, len(files), "files", round(os.path.getsize(out) / 1e6, 1), "MB")
