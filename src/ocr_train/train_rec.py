# -*- coding: utf-8 -*-
"""Fine-tune PP-OCRv6_medium_rec with the extended dict (M2.1 / M2.4).

Train path (M2.0 = A2+A3): head-only fine-tune on a subset, CPU (Paddle is
CPU-only). Full fine-tune on CPU is infeasible (~4.7 days/epoch on the full
202,740 train lines, anchored on the measured 0.80 s/line forward).

PREREQUISITE: ``paddlex repo install PaddleOCR`` (registers the model for
training). Without it build_trainer raises
"'PP-OCRv6_medium_rec' is not a registered model name".

Dict/head (M2.2a): decode = ["blank"] + dict + [" "]; base head 18710 =
1 + 18708 + 1. Extended dict = 16152 -> new_head = 16154.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from env_check import check  # noqa: E402

check()

from paddlex.utils.config import get_config  # noqa: E402
from paddlex import build_trainer  # noqa: E402

EXTENDED_DICT = ROOT / "configs" / "dict_extended.txt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "rec_v6_medium_extended.yml"))
    ap.add_argument("--dataset-dir", default=str(ROOT / "outputs" / "train_smoke"))
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--output", default=str(ROOT / "outputs" / "train_smoke" / "run"))
    args = ap.parse_args()

    assert args.batch == 8, "BATCH must be 8 (RC5)"
    n_dict = len(EXTENDED_DICT.read_text("utf-8").splitlines())
    new_head = n_dict + 2
    print(f"extended dict: {n_dict} chars -> new_head = {new_head}")

    cfg = get_config(args.config)
    cfg.Global.mode = "train"
    cfg.Global.dataset_dir = args.dataset_dir
    cfg.Global.device = args.device
    cfg.Global.output = args.output
    cfg.Train.epochs_iters = args.epochs
    cfg.Train.batch_size = args.batch

    # Head/dict override live in the PaddleOCR repo config; attempt nested
    # override if the keys are present, otherwise instruct the user.
    try:
        cfg.Architecture.Backbone.head.out_channels = new_head
        cfg.PostProcess.character_dict = str(EXTENDED_DICT)
        print("applied head/dict override via config")
    except Exception as e:
        print(f"NOTE: set head out_channels={new_head} and "
              f"PostProcess.character_dict={EXTENDED_DICT} in the PaddleOCR "
              f"repo config manually ({repr(e)[:80]})")

    print("building trainer ...")
    trainer = build_trainer(cfg)
    print("training ...")
    trainer.train()
    print("TRAIN DONE ->", args.output)


if __name__ == "__main__":
    main()