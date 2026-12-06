# -*- coding: utf-8 -*-
"""Launch PaddleOCR training with the project add-ons (plan section 7).

    python 02_code/train.py -c 02_code/configs/ppocrv6_m5.yml
    python 02_code/train.py -c 02_code/configs/ppocrv6_m5.yml -o Global.epoch_num=8 \
        Global.save_model_dir=./outputs/checkpoints/main

What it adds on top of ``third_party/PaddleOCR/tools/train.py``:
  * registers ``BudgetSampler`` so the config can name it;
  * swaps TIA's slow ``WarpMLS`` for ``FastWarpMLS``;
  * caps Paddle's GPU pool (``FLAGS_gpu_memory_limit_mb``, default 7200) so memory
    never spills into shared system RAM;
  * refuses to start when the GPU is busy (shared laptop; ``M5_FORCE_GPU=1`` skips);
  * runs from the repo root so the config's relative paths work.
Use ``--paddleocr <dir>`` to point to another PaddleOCR checkout (pinned: 5cf92330).
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
REPO = CODE.parent


def main() -> None:
    argv = sys.argv[1:]
    paddleocr = REPO / "third_party" / "PaddleOCR"
    if argv[:1] == ["--paddleocr"]:
        paddleocr, argv = Path(argv[1]).resolve(), argv[2:]
    if not (paddleocr / "tools" / "train.py").exists():
        raise SystemExit(f"PaddleOCR not found at {paddleocr} (plan P1.1)")

    sys.path.insert(0, str(CODE))
    from m5ocr.gpu_guard import require_free_gpu
    require_free_gpu(6500, "training")

    os.environ.setdefault("FLAGS_gpu_memory_limit_mb", "7200")
    os.chdir(REPO)
    sys.path.insert(0, str(paddleocr))

    import ppocr.data as pdata
    import ppocr.data.imaug.text_image_aug.augment as tia
    from m5ocr.budget_sampler import BudgetSampler
    from m5ocr.fast_warp_mls import FastWarpMLS

    pdata.BudgetSampler = BudgetSampler      # build_dataloader() resolves the sampler by name
    tia.WarpMLS = FastWarpMLS

    sys.argv = [str(paddleocr / "tools" / "train.py")] + argv
    runpy.run_path(str(paddleocr / "tools" / "train.py"), run_name="__main__")


if __name__ == "__main__":
    main()
