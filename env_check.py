# -*- coding: utf-8 -*-
"""Environment gate (M1.0 / RC3).

Fail-fast assertions for the main evaluation environment. Run at the start of
every script via ``from env_check import check; check()``.
"""
from __future__ import annotations

import sys

EXPECTED = {
    "python": (3, 13),
    "cv2": "5.1",
    "paddle": "3.3.1",
    "torch": "2.14.1+cu126",
}


def _major_minor(version: str) -> str:
    parts = version.split("+")[0].split(".")
    return ".".join(parts[:2])


def check() -> None:
    errors: list[str] = []

    if sys.version_info[:2] != EXPECTED["python"]:
        errors.append(
            f"Python {sys.version_info.major}.{sys.version_info.minor} "
            f"!= expected {EXPECTED['python'][0]}.{EXPECTED['python'][1]}"
        )

    # NOTE: torch must be imported BEFORE paddle. Importing paddle first loads a
    # conflicting DLL and makes torch fail with WinError 127 (shm.dll).
    import torch

    if not torch.__version__.startswith(EXPECTED["torch"]):
        errors.append(f"torch {torch.__version__} != expected {EXPECTED['torch']}")
    if not torch.cuda.is_available():
        errors.append("torch.cuda.is_available() is False; expected True (RTX 4060)")
    else:
        name = torch.cuda.get_device_name(0)
        if "4060" not in name:
            errors.append(f"CUDA device '{name}' is not the expected RTX 4060")

    import cv2

    if _major_minor(cv2.__version__) != EXPECTED["cv2"]:
        errors.append(f"cv2 {cv2.__version__} != expected {EXPECTED['cv2']}")

    import paddle

    if not paddle.__version__.startswith(EXPECTED["paddle"]):
        errors.append(f"paddle {paddle.__version__} != expected {EXPECTED['paddle']}")
    if paddle.is_compiled_with_cuda():
        errors.append("paddle is CUDA-compiled; expected CPU-only (is_compiled_with_cuda=False)")

    if errors:
        raise SystemExit("ENV GATE FAILED:\n  - " + "\n  - ".join(errors))


if __name__ == "__main__":
    check()
    print("ENV GATE PASSED: Python 3.13, cv2 5.1, Paddle 3.3.1 CPU-only, torch 2.14.1+cu126 CUDA (RTX 4060)")