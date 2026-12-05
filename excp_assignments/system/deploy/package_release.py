"""
package_release.py - build the deployable release archive with a SHA-256 manifest.

    python package_release.py            # writes out/pulmoscan_release_<version>.zip and out/MANIFEST.sha256

Contents: server (backend without data / uploads / caches), the built dashboard (frontend dist), deployment files,
the device firmware sources and the device simulator.  Large or private things are excluded on purpose:
node_modules, data/, uploads/, __pycache__, *.keras weights, demo databases.
"""
import hashlib
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
VERSION = "0.1"
OUT = os.path.join(HERE, "out")

INCLUDE = [
    ("respiratory-dashboard/backend", ""),
    ("respiratory-dashboard/frontend/dist", ""),
    ("respiratory-dashboard/frontend/package.json", ""),
    ("respiratory-dashboard/frontend/package-lock.json", ""),
    ("respiratory-dashboard/frontend/src", ""),
    ("respiratory-dashboard/README.md", ""),
    ("excp_assignments/system/deploy", ""),
    ("excp_assignments/system/firmware", ""),
    ("excp_assignments/system/device_sim", ""),
    ("excp_assignments/design_files/schema_sessions.sql", ""),
    ("excp_assignments/design_files/api_spec.yaml", ""),
]
SKIP_DIRS = {"__pycache__", "node_modules", "data", "uploads", "out", "build", "sd_card", ".venv", ".git"}
SKIP_EXT = {".pyc", ".keras", ".h5", ".pdb", ".lib", ".dll", ".exe", ".db"}


def files():
    for rel, _ in INCLUDE:
        p = os.path.join(ROOT, rel)
        if os.path.isfile(p):
            yield p
            continue
        for dp, dn, fn in os.walk(p):
            dn[:] = [d for d in dn if d not in SKIP_DIRS]
            for f in fn:
                if os.path.splitext(f)[1].lower() in SKIP_EXT:
                    continue
                yield os.path.join(dp, f)


def main():
    os.makedirs(OUT, exist_ok=True)
    zpath = os.path.join(OUT, f"pulmoscan_release_{VERSION}.zip")
    lines = []
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(files())):
            arc = os.path.relpath(p, ROOT).replace("\\", "/")
            data = open(p, "rb").read()
            lines.append(f"{hashlib.sha256(data).hexdigest()}  {arc}")
            z.writestr(arc, data)
        manifest = "\n".join(lines) + "\n"
        z.writestr("MANIFEST.sha256", manifest)
    open(os.path.join(OUT, "MANIFEST.sha256"), "w", encoding="utf-8").write(manifest)
    print(f"{zpath}  {os.path.getsize(zpath) / 1e6:.2f} MB, {len(lines)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
