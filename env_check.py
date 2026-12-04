# -*- coding: utf-8 -*-
"""Environment check (M1.0, rewritten in plan v2 M1.2).

Portable across team machines (e.g. RTX 4060 + Paddle CPU, RTX 5060 + Paddle
GPU): it fails only when something the code really needs is missing, and
otherwise prints what the machine has so it can be quoted as evidence.

Run at the start of every script::

    from env_check import check
    check()                    # evaluation: GPU optional
    check(require_gpu=True)    # training: needs Paddle compiled with CUDA + a visible GPU

``python env_check.py`` prints the report; ``--require-gpu`` applies the
training requirement.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys

MIN_PYTHON = (3, 10)


def _version(module_name: str) -> str | None:
    """Import ``module_name`` and return its version, or None if it is missing."""
    try:
        mod = importlib.import_module(module_name)
    except Exception:  # noqa: BLE001 - any import failure means "not usable"
        return None
    return str(getattr(mod, "__version__", "?"))


def check(require_gpu: bool = False, verbose: bool = True) -> dict:
    errors: list[str] = []
    info: dict = {"python": sys.version.split()[0]}

    if sys.version_info[:2] < MIN_PYTHON:
        errors.append(f"Python {info['python']} < {MIN_PYTHON[0]}.{MIN_PYTHON[1]}")

    # Import torch BEFORE paddle when it is installed: importing paddle first
    # loads a conflicting DLL on Windows and torch then fails with
    # WinError 127 (shm.dll) (found by Khanh, 2026-12-03). torch is optional.
    if importlib.util.find_spec("torch") is not None:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda"] = torch.cuda.is_available()
        if info["torch_cuda"]:
            info["torch_gpu"] = torch.cuda.get_device_name(0)

    for name in ("cv2", "paddle", "paddleocr"):
        ver = _version(name)
        info[name] = ver
        if ver is None:
            errors.append(f"cannot import {name}")

    if info.get("paddle"):
        import paddle

        info["paddle_cuda_build"] = bool(paddle.is_compiled_with_cuda())
        gpus = paddle.device.cuda.device_count() if info["paddle_cuda_build"] else 0
        info["paddle_gpus"] = gpus
        if require_gpu and not (info["paddle_cuda_build"] and gpus > 0):
            errors.append(
                "training needs Paddle with CUDA and a visible GPU "
                f"(cuda build={info['paddle_cuda_build']}, gpus={gpus}); "
                "use the GPU venv (plan v2 M1.3)"
            )

    if verbose:
        print("ENV:", ", ".join(f"{k}={v}" for k, v in info.items()))
    if errors:
        raise SystemExit("ENV CHECK FAILED:\n  - " + "\n  - ".join(errors))
    return info


if __name__ == "__main__":
    check(require_gpu="--require-gpu" in sys.argv[1:])
    print("ENV CHECK PASSED")
