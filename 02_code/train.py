# -*- coding: utf-8 -*-
"""Launch PaddleOCR training with the project add-ons (plan section 7).

    python 02_code/train.py -c 02_code/configs/ppocrv6_m5.yml
    python 02_code/train.py -c 02_code/configs/ppocrv6_m5.yml -o Global.epoch_num=8 \
        Global.save_model_dir=./outputs/checkpoints/main
    # after a crash or restart: same command plus --resume
    python 02_code/train.py --resume -c 02_code/configs/ppocrv6_m5.yml -o ...

What it adds on top of ``third_party/PaddleOCR/tools/train.py``:
  * registers ``BudgetSampler`` so the config can name it;
  * swaps TIA's slow ``WarpMLS`` for ``FastWarpMLS``;
  * caps Paddle's GPU pool (``FLAGS_gpu_memory_limit_mb``, default 7200) so memory
    never spills into shared system RAM;
  * refuses to start when the GPU is busy (shared laptop; ``M5_FORCE_GPU=1`` skips);
  * saves a resumable checkpoint every ``--save-every`` steps (default 1000) and
    ``--resume`` continues from the last one at the exact batch (``m5ocr/resume.py``);
    for that the train line order is shuffled with seed 1024 instead of OS entropy;
  * runs from the repo root so the config's relative paths work.
Use ``--paddleocr <dir>`` to point to another PaddleOCR checkout (pinned: 5cf92330).
"""
from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path

import yaml

CODE = Path(__file__).resolve().parent
REPO = CODE.parent


def save_model_dir(argv: list[str]) -> Path:
    """Global.save_model_dir from the -o overrides, else from the -c config."""
    for i, a in enumerate(argv):
        if a.startswith("Global.save_model_dir="):
            return REPO / a.split("=", 1)[1]
    cfg = argv[argv.index("-c") + 1]
    with open(REPO / cfg, encoding="utf-8") as f:
        return REPO / yaml.safe_load(f)["Global"]["save_model_dir"]


def main() -> None:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--paddleocr", type=Path, default=REPO / "third_party" / "PaddleOCR")
    ap.add_argument("--save-every", type=int, default=1000,
                    help="steps between resumable checkpoints (0 = off)")
    ap.add_argument("--resume", action="store_true",
                    help="continue from <save_model_dir>/resume.txt")
    ap.add_argument("--stop-after", type=int, default=None, help=argparse.SUPPRESS)  # tests
    a, argv = ap.parse_known_args()
    paddleocr = a.paddleocr.resolve()
    if not (paddleocr / "tools" / "train.py").exists():
        raise SystemExit(f"PaddleOCR not found at {paddleocr} (plan P1.1)")

    # must be set before anything imports paddle (paddle reads FLAGS_* at import time)
    os.environ.setdefault("FLAGS_gpu_memory_limit_mb", "7200")
    os.chdir(REPO)
    sys.path.insert(0, str(CODE))
    from m5ocr import resume as m5resume

    resume = None
    if a.resume:
        resume = m5resume.read_pointer(save_model_dir(argv))
        if resume is None:
            raise SystemExit(f"--resume: no {m5resume.POINTER} in {save_model_dir(argv)}")
        opt = f"Global.checkpoints={resume['prefix']}"
        if "-o" in argv:            # a second -o would replace the first one
            argv.insert(argv.index("-o") + 1, opt)
        else:
            argv += ["-o", opt]

    from m5ocr.gpu_guard import require_free_gpu
    require_free_gpu(6500, "training")

    sys.path.insert(0, str(paddleocr))

    import ppocr.data as pdata
    import ppocr.data.imaug.text_image_aug.augment as tia
    import tools.program as program
    from m5ocr.budget_sampler import BudgetSampler
    from m5ocr.fast_warp_mls import FastWarpMLS

    pdata.BudgetSampler = BudgetSampler      # build_dataloader() resolves the sampler by name
    # same train line order in every process (PaddleOCR draws it from OS entropy), so that
    # --resume skips exactly the lines already trained; 1024 = Global.seed of our configs
    pdata.MultiScaleDataSet = m5resume.seeded_dataset(pdata.MultiScaleDataSet, 1024)
    tia.WarpMLS = FastWarpMLS
    m5resume.install(program, a.save_every, resume, a.stop_after)

    sys.argv = [str(paddleocr / "tools" / "train.py")] + argv
    runpy.run_path(str(paddleocr / "tools" / "train.py"), run_name="__main__")


if __name__ == "__main__":
    main()
