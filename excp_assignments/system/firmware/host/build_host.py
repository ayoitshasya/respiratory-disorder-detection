"""Build pulmo_core for the PC with `zig cc` (pip install ziglang) - or any C99 compiler via CC=...

    python host/build_host.py            # builds host/build/pulmo_core.dll (or .so) and host/build/test_core.exe
    python host/build_host.py --run      # ... and runs the C test bench

The same C files are compiled by ESP-IDF for the device; nothing here is device specific.
"""
import os, subprocess, sys, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(HERE, "..", "components", "pulmo_core")
OUT = os.path.join(HERE, "build")
SRCS = [os.path.join(CORE, f) for f in ("pulmo_dsp.c", "pulmo_tables.c", "pulmo_logic.c", "pulmo_session.c", "pulmo_json.c")]
INC = os.path.join(CORE, "include")
WIN = os.name == "nt"


def compiler():
    cc = os.environ.get("CC")
    if cc:
        return cc.split()
    for name in ("gcc", "clang", "cc"):
        if shutil.which(name):
            return [name]
    try:
        import ziglang  # noqa: F401
        return [sys.executable, "-m", "ziglang", "cc"]
    except ImportError:
        sys.exit("no C compiler: pip install ziglang  (or set CC=gcc)")


def run(cmd):
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def build():
    os.makedirs(OUT, exist_ok=True)
    cc = compiler()
    common = ["-O2", "-std=c99", "-Wall", "-Wextra", "-Wno-unused-parameter", "-I" + INC]
    dll = os.path.join(OUT, "pulmo_core.dll" if WIN else "libpulmo_core.so")
    run(cc + common + ["-shared", "-DPULMO_BUILD_DLL", "-o", dll] + SRCS + ([] if WIN else ["-lm", "-fPIC"]))
    exe = os.path.join(OUT, "test_core.exe" if WIN else "test_core")
    run(cc + common + ["-o", exe, os.path.join(HERE, "test_core.c")] + SRCS + ([] if WIN else ["-lm"]))
    return dll, exe


if __name__ == "__main__":
    dll, exe = build()
    if "--run" in sys.argv:
        r = subprocess.run([exe], cwd=OUT)
        sys.exit(r.returncode)
