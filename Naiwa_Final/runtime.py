"""Locate the numerical Python environment independently of Blender's Python."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys


def simulation_python():
    if all(importlib.util.find_spec(name) is not None for name in ("numpy","taichi")):
        return sys.executable
    root=Path(__file__).resolve().parent
    candidates = []
    if os.environ.get("NAIWA_PYTHON"):
        candidates.append(Path(os.environ["NAIWA_PYTHON"]))
    candidates.extend((root/".venv/Scripts/python.exe", root/".venv/bin/python"))
    if os.name=="nt":
        local=Path(os.environ.get("LOCALAPPDATA",Path.home()/"AppData/Local"))
        candidates.append(local/"NaiwaACG/runtime/Scripts/python.exe")
    for path in candidates:
        if path.is_file():
            probe = subprocess.run([str(path),"-c",
                "import importlib.util as u; raise SystemExit(not all(u.find_spec(m) for m in ('numpy','taichi')))"],
                stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            if probe.returncode==0:
                return str(path)
    raise SystemExit("Install requirements.txt with Python 3.11 in .venv, or set NAIWA_PYTHON. See README.md.")
