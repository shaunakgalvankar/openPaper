# Copyright 2026 Shaunak Galvankar
# SPDX-License-Identifier: Apache-2.0
"""Runs the matplotlib code that models write, in a process of its own.

The code gets an empty working directory, a time limit and none of your
environment variables, so it cannot read your API keys from the environment. It
is still able to read your files and use the network: for real isolation, run
PaperOrchestra in Docker.
"""

import os
import re
import signal
import subprocess
import sys
import tempfile
from typing import Optional, Tuple

TIMEOUT_SECONDS = 120

_RUNNER = r"""
import glob, os, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (110, 120))
    resource.setrlimit(resource.RLIMIT_FSIZE, (200 << 20, 200 << 20))
except Exception:
    pass
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Models often end with plt.show() or plt.close(), which would lose the figure.
plt.show = lambda *a, **k: None
plt.close = lambda *a, **k: None

code_path, out_path = sys.argv[1], sys.argv[2]
with open(code_path, encoding="utf-8") as f:
    exec(compile(f.read(), "figure.py", "exec"), {"__name__": "__main__"})

if plt.get_fignums():
    plt.savefig(out_path, format="jpeg", bbox_inches="tight", dpi=300)
else:
    saved = [p for p in glob.glob("*") if p.lower().endswith((".png", ".jpg", ".jpeg"))]
    if not saved:
        sys.exit("The code ran but did not create a figure.")
    os.replace(max(saved, key=os.path.getmtime), out_path)
"""


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    if blocks:
        return max(blocks, key=len).strip()
    return re.sub(r"^```(?:python|py)?\s*", "", text.strip()).rstrip("`").strip()


def run_plot_code(text: str, timeout: int = TIMEOUT_SECONDS) -> Tuple[Optional[bytes], str]:
    """Runs plotting code. Returns (image bytes, "") or (None, error message)."""
    # ignore_cleanup_errors: a killed process may still be writing.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        work = os.path.join(folder, "work")
        os.mkdir(work)
        runner = os.path.join(folder, "runner.py")
        code = os.path.join(folder, "code.py")
        out = os.path.join(folder, "figure.out")
        with open(runner, "w", encoding="utf-8") as f:
            f.write(_RUNNER)
        with open(code, "w", encoding="utf-8") as f:
            f.write(extract_code(text))

        # Keeps matplotlib's font cache between figures; everything else is dropped.
        cache = os.path.join(tempfile.gettempdir(), f"paper_orchestra_mpl_{os.getuid()}") \
            if hasattr(os, "getuid") else folder
        os.makedirs(cache, mode=0o700, exist_ok=True)
        env = {"PATH": os.environ.get("PATH", ""), "HOME": work, "TMPDIR": work,
               "MPLCONFIGDIR": cache, "MPLBACKEND": "Agg", "LANG": "C.UTF-8"}  # fmt: skip
        if os.name == "nt":
            env.update({k: os.environ[k] for k in ("SYSTEMROOT", "TEMP") if k in os.environ})

        process = subprocess.Popen(
            [sys.executable, "-I", runner, code, out],
            cwd=work,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=os.name != "nt",
        )
        try:
            _, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                process.kill()
            else:
                os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            return None, f"The code did not finish within {timeout} seconds."

        if process.returncode == 0 and os.path.exists(out):
            with open(out, "rb") as f:
                return f.read(), ""
        return None, (stderr or f"exit code {process.returncode}").strip()[-1500:]
