# -*- coding: utf-8 -*-
"""Sampled / full text-line recognition evaluation on M5HisDoc test split.

Outputs per-model ``predictions_*.jsonl`` + ``metrics_*.json`` + ``summary_*.md``
under ``data/Report/<model>/``. Baseline numbers MUST be read from
``metrics_<tag>.json`` (never hardcoded).

Env gate runs first (M1.0). ``BATCH`` is locked to 8 (RC5): batch invariance
only holds at batch=8 for the ONNX models.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from env_check import check  # noqa: E402

check()

from ocr_bench import metrics as M  # noqa: E402
from ocr_bench.dataset import REPORT, load_image, label_lines, sample_ids  # noqa: E402
from ocr_bench.crop import order_quad, rectify  # noqa: E402
from ocr_models import paddle_rec, rapidocr_rec  # noqa: E402

PADDLE_MODELS = ["PP-OCRv6_medium_rec", "PP-OCRv5_server_rec", "PP-OCRv5_mobile_rec"]
RAPID_MODELS = [rapidocr_rec.SMALL, rapidocr_rec.TINY]
ALL_MODELS = PADDLE_MODELS + RAPID_MODELS
LOCKED_BATCH = 8


def model_dict(name: str) -> set[str]:
    if name == rapidocr_rec.SMALL:
        p = Path(__file__).resolve().parents[1] / "data" / "M5HisDoc" / "char_dict.txt"
        # RapidOCR v6 dict ships with the package; fall back to bundled copy.
        import rapidocr
        pkg = Path(rapidocr.__file__).parent / "models" / "ppocrv6_dict.txt"
        p = pkg if pkg.exists() else p
        return set(p.read_text("utf-8").splitlines())
    if name == rapidocr_rec.TINY:
        import rapidocr
        p = Path(rapidocr.__file__).parent / "models" / "ppocrv6_tiny_dict.txt"
        return set(p.read_text("utf-8").splitlines())
    import yaml
    yml = Path.home() / ".paddlex" / "official_models" / name / "inference.yml"
    obj = yaml.safe_load(yml.read_text("utf-8", errors="replace"))
    return set(obj["PostProcess"]["character_dict"])


def build_model(name: str):
    if name in PADDLE_MODELS:
        return paddle_rec.build(name)
    return rapidocr_rec.build(name)


def collect(sampled_ids: list[str], max_lines: int | None) -> dict[str, list[dict]]:
    data: dict[str, list[dict]] = defaultdict(list)
    for subset in ("regular", "hard"):
        for iid in sampled_ids:
            img = load_image(subset, iid)
            if img is None:
                continue
            for idx, (pts, text) in enumerate(label_lines(subset, iid)):
                crop = rectify(img, order_quad(pts))
                if crop.size == 0:
                    continue
                data[subset].append(
                    dict(image_id=iid, line_index=idx, gt=text, crop=crop, shape=list(crop.shape))
                )
            if max_lines is not None and len(data[subset]) >= max_lines:
                data[subset] = data[subset][:max_lines]
                break
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ALL_MODELS)
    ap.add_argument("--n-images", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-lines", type=int, default=None)
    ap.add_argument("--batch", type=int, default=LOCKED_BATCH)
    ap.add_argument("--tag", default="sample100")
    args = ap.parse_args()

    assert args.batch == LOCKED_BATCH, f"BATCH must be {LOCKED_BATCH} (RC5), got {args.batch}"

    sampled = sample_ids(args.n_images, args.seed)
    print("sampled test IDs", len(sampled), sampled[:5], "...")

    data = collect(sampled, args.max_lines)
    print("lines regular/hard", len(data["regular"]), len(data["hard"]))

    overall = []
    REPORT.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        out_dir = REPORT / name
        out_dir.mkdir(parents=True, exist_ok=True)
        print("\n==>", name)
        run = build_model(name)
        vocab = model_dict(name)
        results: dict[str, list[dict]] = defaultdict(list)
        timings = {}
        for subset in ("regular", "hard"):
            rows = data[subset]
            t0 = time.perf_counter()
            for start in range(0, len(rows), args.batch):
                batch = rows[start:start + args.batch]
                try:
                    texts, scores = run([r["crop"] for r in batch])
                except Exception as e:
                    print("batch failed", repr(e)[:150])
                    texts, scores = [], []
                    for r in batch:
                        t, s = run([r["crop"]])
                        texts.append(t[0] if t else "")
                        scores.append(s[0] if s else 0.0)
                for i, r in enumerate(batch):
                    r["pred"] = texts[i] if i < len(texts) else ""
                    r["score"] = scores[i] if i < len(scores) else 0.0
                    results[subset].append(r)
            timings[subset] = round((time.perf_counter() - t0) / max(len(rows), 1), 5)
            with (out_dir / f"predictions_{subset}_{args.tag}.jsonl").open("w", encoding="utf-8") as f:
                for r in results[subset]:
                    f.write(json.dumps(
                        dict(image_id=r["image_id"], line_index=r["line_index"],
                             gt=r["gt"], pred=r["pred"], score=r["score"], shape=r["shape"]),
                        ensure_ascii=False) + "\n")

        metrics = {
            "model": name,
            "tag": args.tag,
            "split": "test",
            "sample_ids": sampled,
            "n_images_per_subset": len(sampled),
            "seed": args.seed,
            "batch": args.batch,
            "sec_per_line": timings,
            "subsets": {s: M.summarize(results[s], vocab) for s in ("regular", "hard")},
        }
        all_rows = results["regular"] + results["hard"]
        metrics["overall"] = M.summarize(all_rows, vocab)
        metrics["page"] = {s: M.page_metrics(results[s]) for s in ("regular", "hard")}
        (out_dir / f"metrics_{args.tag}.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), "utf-8")

        md = [f"# {name} — M5HisDoc test ({args.tag})", "",
              f"- Sample: {len(sampled)} IDs/subset (seed {args.seed}, batch {args.batch}), "
              f"regular {len(data['regular'])} lines, hard {len(data['hard'])} lines",
              f"- Dictionary: {len(vocab)} chars", "",
              "| Subset | lines | EM | EM 95% CI | AR (=1−NED_GT) | CR | NED | OOV line rate | empty | sec/line |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for s in ("regular", "hard", "overall"):
            m = metrics[s] if s == "overall" else metrics["subsets"][s]
            md.append(f"| {s} | {m['lines']} | {m['exact_match_CR']:.4f} | {m['CR_wilson95']} | "
                      f"{m['char_accuracy_1_minus_NED']:.4f} | {m['CR_paper']:.4f} | {m['NED_paper']:.4f} | "
                      f"{m['oov_line_rate']:.4f} | {m['empty_predictions']} | {timings.get(s, '-')} |")
        (out_dir / f"summary_{args.tag}.md").write_text("\n".join(md) + "\n", "utf-8")
        for s in ("regular", "hard"):
            mm = metrics["subsets"][s]
            print(s, "EM", mm["exact_match_CR"], "AR", mm["char_accuracy_1_minus_NED"],
                  "oov", mm["oov_line_rate"], "sec/line", timings[s])
        overall.append((name, metrics))

    lines = ["# M5HisDoc test — recognition benchmark summary", "",
             f"Tag: `{args.tag}` | {len(sampled)} IDs/subset, seed {args.seed}, batch {args.batch}", "",
             "| Model | R EM | R AR | H EM | H AR | All EM | sec/line (R/H) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, m in overall:
        r, h, a = m["subsets"]["regular"], m["subsets"]["hard"], m["overall"]
        lines.append(f"| {name} | {r['exact_match_CR']:.4f} | {r['char_accuracy_1_minus_NED']:.4f} | "
                     f"{h['exact_match_CR']:.4f} | {h['char_accuracy_1_minus_NED']:.4f} | "
                     f"{a['exact_match_CR']:.4f} | {m['sec_per_line']['regular']}/{m['sec_per_line']['hard']} |")
    (REPORT / f"summary_{args.tag}.md").write_text("\n".join(lines) + "\n", "utf-8")
    print("\nWrote", REPORT / f"summary_{args.tag}.md")


if __name__ == "__main__":
    main()