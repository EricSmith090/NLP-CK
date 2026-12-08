# -*- coding: utf-8 -*-
"""Export a training checkpoint, run it on val and score it (plan P2 / P3.2).

    python 02_code/eval_val.py --config 02_code/configs/ppocrv6_m5.yml \
        --checkpoint outputs/checkpoints/p21_randhead/latest --name p21_randhead
    python 02_code/eval_val.py ... --pages 0      # 0 = the whole val split (P3.2)

Steps (each skipped when its output already exists):
  1. PaddleOCR tools/export_model.py  -> outputs/checkpoints/export/<name>/
  2. predict.py on outputs/crops/val  -> outputs/pred/val<pages|all>_<name>.jsonl
  3. evaluate_ar.py (whitespace removed, the plan's rule) and appends a row to
     outputs/results/val_log.csv; prints the --keep-spaces numbers as well.
Never touches the test split.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd: list[str], env: dict | None = None) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=REPO, check=True, env=env)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True, help="prefix, e.g. .../latest")
    ap.add_argument("--name", required=True)
    ap.add_argument("--pages", type=int, default=300, help="first N val pages; 0 = all")
    a = ap.parse_args()

    export_dir = REPO / "outputs" / "checkpoints" / "export" / a.name
    tag = f"val{a.pages}" if a.pages else "valall"
    pred = REPO / "outputs" / "pred" / f"{tag}_{a.name}.jsonl"
    env = dict(os.environ, PYTHONIOENCODING="utf-8")

    if not (export_dir / "inference.pdiparams").exists():
        run([PY, "-W", "ignore", REPO / "third_party" / "PaddleOCR" / "tools" / "export_model.py",
             "-c", a.config, "-o", f"Global.pretrained_model={a.checkpoint}",
             f"Global.save_inference_dir={export_dir}"], env)
    if not pred.exists():
        cmd = [PY, "-W", "ignore", REPO / "02_code" / "predict.py", "--model", export_dir,
               "--manifest", REPO / "outputs" / "crops" / "val" / "manifest.tsv", "--out", pred]
        if a.pages:
            cmd += ["--pages", a.pages]
        run(cmd, env)
    score = [PY, REPO / "02_code" / "evaluate_ar.py", pred, "--split", "val"]
    if a.pages:
        score += ["--pages", a.pages]
    run(score + ["--keep-spaces"], env)
    run(score + ["--name", f"{a.name} ({tag})", "--checkpoint", a.checkpoint,
                 "--csv", REPO / "outputs" / "results" / "val_log.csv"], env)


if __name__ == "__main__":
    main()
