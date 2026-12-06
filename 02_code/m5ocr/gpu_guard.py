# -*- coding: utf-8 -*-
"""Refuse to start a GPU job when the (shared, 8 GB) GPU is already busy.

The project runs on personal laptops that are also used for games and other GPU
apps. Grabbing ~7 GB of VRAM under a running game crashes one of the two (seen as
CUBLAS_STATUS_EXECUTION_FAILED). Set ``M5_FORCE_GPU=1`` to skip the check.
"""
from __future__ import annotations

import os
import shutil
import subprocess


def gpu_memory_mb() -> tuple[int, int] | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    out = subprocess.run([exe, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=30)
    if out.returncode != 0 or not out.stdout.strip():
        return None
    used, total = (int(x) for x in out.stdout.splitlines()[0].split(","))
    return used, total


def gpu_processes() -> list[str]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    out = subprocess.run([exe], capture_output=True, text=True, timeout=30).stdout.splitlines()
    rows = [l for l in out if l.startswith("|") and (" C " in l or " G " in l or "C+G" in l)]
    return [" ".join(r.strip("| ").split()) for r in rows]


def require_free_gpu(need_mb: int, what: str = "this job") -> None:
    """Exit unless at least ``need_mb`` of VRAM is free (or M5_FORCE_GPU=1)."""
    if os.environ.get("M5_FORCE_GPU") == "1":
        return
    mem = gpu_memory_mb()
    if mem is None:
        return
    used, total = mem
    free = total - used
    if free < need_mb:
        procs = "\n  ".join(gpu_processes()) or "(none listed)"
        raise SystemExit(
            f"GPU busy: {free} MB free of {total} MB, {what} needs about {need_mb} MB.\n"
            f"Processes on the GPU:\n  {procs}\n"
            f"Close games / GPU apps first, or set M5_FORCE_GPU=1 to run anyway.")
