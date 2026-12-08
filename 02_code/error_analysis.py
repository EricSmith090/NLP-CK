# -*- coding: utf-8 -*-
"""Error analysis of two protocol-A prediction files (plan P5.1). CPU only.

Compares the original PP-OCRv6 (``--base``) with the group's model (``--ours``)
on the same lines and writes, under ``--out``:

  summary.md      overall scores, line outcomes, AR by line length, character
                  accuracy by training frequency, top confusions / deletions / insertions
  lines.csv       one row per line with both predictions and their diffs
                  (UTF-8 with BOM so Excel shows the characters)
  confusions.csv  every substitution of --ours: label char, predicted char, count
  examples/       crop images + examples.md: lines the group's model fixes, lines
                  both models get wrong, lines the group's model breaks

    python 02_code/error_analysis.py --base outputs/pred/val300_official.jsonl \
        --ours outputs/pred/val300_p3_ep8.jsonl --split val --pages 300 \
        --out outputs/error_analysis/val300_p3_ep8

Labels are read from the original label files (evaluate_ar.ground_truth), and the
per-line S/D/I totals are checked against evaluate_ar, so every table here adds up
to the AR that is reported. Diff notation: [g→p] substitution, [-g] deletion,
[+p] insertion.
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_ar as ev  # noqa: E402
from m5ocr.metrics import normalize  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
MODELS = ("base", "ours")
LEN_BINS = [(1, 5), (6, 10), (11, 20), (21, 30), (31, None)]
FREQ_BINS = [(0, 0), (1, 4), (5, 19), (20, 99), (100, None)]
OUTCOMES = {
    "both_correct": "both models exact",
    "fixed": "base wrong, ours exact",
    "improved": "both wrong, ours fewer errors",
    "same": "both wrong, same number of errors",
    "worse": "both wrong, ours more errors",
    "regressed": "base exact, ours wrong",
}


def align_ops(gt: str, pred: str) -> list[tuple[str, str, str]]:
    """Minimum edit-distance alignment gt -> pred as ``(op, gt_char, pred_char)``.

    ``op`` is M (match), S, D or I. The tie-breaking is the same as
    ``metrics.align_counts``, so the counts agree with the reported AR.
    """
    n, m = len(gt), len(pred)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        gi, row, prev = gt[i - 1], dp[i], dp[i - 1]
        for j in range(1, m + 1):
            row[j] = min(prev[j - 1] + (gi != pred[j - 1]), prev[j] + 1, row[j - 1] + 1)
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (gt[i - 1] != pred[j - 1]):
            ops.append(("M" if gt[i - 1] == pred[j - 1] else "S", gt[i - 1], pred[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("D", gt[i - 1], ""))
            i -= 1
        else:
            ops.append(("I", "", pred[j - 1]))
            j -= 1
    return ops[::-1]


def sdi(ops) -> tuple[int, int, int]:
    c = Counter(op for op, _, _ in ops)
    return c["S"], c["D"], c["I"]


def render_diff(ops) -> str:
    out = []
    for op, g, p in ops:
        out.append(g if op == "M" else f"[{g}→{p}]" if op == "S" else f"[-{g}]" if op == "D" else f"[+{p}]")
    return "".join(out)


def outcome(err_base: int, err_ours: int) -> str:
    if err_base == 0:
        return "both_correct" if err_ours == 0 else "regressed"
    if err_ours == 0:
        return "fixed"
    return "improved" if err_ours < err_base else "same" if err_ours == err_base else "worse"


def bin_label(lo: int, hi: int | None) -> str:
    if hi is None:
        return f"≥{lo}"
    return str(lo) if lo == hi else f"{lo}–{hi}"


def find_bin(x: int, bins) -> str:
    for lo, hi in bins:
        if x >= lo and (hi is None or x <= hi):
            return bin_label(lo, hi)
    return "other"


def train_frequency(path: Path) -> Counter | None:
    if not path.exists():
        return None
    freq: Counter = Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                freq.update(parts[1])
    return freq


def load_manifest(split: str) -> tuple[dict, Path]:
    root = REPO / "outputs" / "crops" / split
    out = {}
    if (root / "manifest.tsv").exists():
        with open(root / "manifest.tsv", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                out[(r["subset"], r["page_id"], int(r["line_id"]))] = r["path"]
    return out, root


def ar(err: int, n: int) -> str:
    return f"{100.0 * (1 - err / n):.2f}" if n else "–"


def pct(a: int, b: int) -> str:
    return f"{100.0 * a / b:.2f}" if b else "–"


def md_table(header: list[str], body: list[list]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return lines + [""]


def analyse(gt: dict, preds: dict) -> list[dict]:
    rows = []
    for key in sorted(gt):
        r = {"key": key, "gt": gt[key]}
        for m in MODELS:
            p = normalize(preds[m][key])
            ops = align_ops(gt[key], p)
            r[m], r[m + "_ops"], r[m + "_sdi"] = p, ops, sdi(ops)
            r[m + "_err"] = sum(r[m + "_sdi"])
        r["outcome"] = outcome(r["base_err"], r["ours_err"])
        rows.append(r)
    return rows


def check_totals(rows: list[dict], official: dict, subsets: list[str]) -> None:
    for m in MODELS:
        for s in subsets:
            mine = [sum(r[m + "_sdi"][k] for r in rows if r["key"][0] == s) for k in range(3)]
            sc = official[m][s]
            if mine != [sc.S, sc.D, sc.I]:
                raise SystemExit(f"{m}/{s}: S/D/I {mine} differ from evaluate_ar {[sc.S, sc.D, sc.I]}")


def write_summary(path: Path, a, rows, official, freq, dict_chars) -> None:
    S = a.subsets
    L = [f"# Error analysis: {a.ours.name} vs {a.base.name}", "",
         f"Split `{a.split}`" + (f", first {a.pages} pages" if a.pages else ", all pages")
         + f". base = `{a.base}`, ours = `{a.ours}`. Whitespace removed from predictions "
         "(same rule as evaluate_ar). Diff notation: [g→p] substitution, [-g] deletion, [+p] insertion.", ""]

    L += ["## 1. Overall", ""]
    body = []
    for s in S:
        for m in MODELS:
            d = official[m][s].as_dict()
            body.append([s, m, f"{d['AR']:.2f}", f"{d['CR']:.2f}", d["N"], d["S"], d["D"], d["I"],
                         f"{d['line_acc']:.2f}", d["empty_pred"]])
    L += md_table(["subset", "model", "AR", "CR", "N chars", "S", "D", "I", "exact lines %", "empty preds"], body)
    if dict_chars is not None:
        oov = Counter(r["key"][0] for r in rows for c in r["gt"] if c not in dict_chars)
        L += [f"Label characters missing from the model dictionary (cannot be recognised): "
              + ", ".join(f"{s} {oov[s]}" for s in S) + ".", ""]

    L += ["## 2. Line outcomes (base → ours)", ""]
    cnt = Counter((r["key"][0], r["outcome"]) for r in rows)
    tot = Counter(r["key"][0] for r in rows)
    L += md_table(["outcome", "meaning"] + [f"{s} lines" for s in S] + [f"{s} %" for s in S],
                  [[o, txt] + [cnt[(s, o)] for s in S] + [pct(cnt[(s, o)], tot[s]) for s in S]
                   for o, txt in OUTCOMES.items()])

    L += ["## 3. AR by line length (label characters)", ""]
    body = []
    for lo, hi in LEN_BINS:
        lab = bin_label(lo, hi)
        for s in S:
            sel = [r for r in rows if r["key"][0] == s and find_bin(len(r["gt"]), LEN_BINS) == lab]
            n = sum(len(r["gt"]) for r in sel)
            body.append([lab, s, len(sel), n, ar(sum(r["base_err"] for r in sel), n),
                         ar(sum(r["ours_err"] for r in sel), n)])
    L += md_table(["length", "subset", "lines", "N chars", "AR base", "AR ours"], body)

    if freq is not None:
        L += ["## 4. Character accuracy by frequency in the training labels", "",
              "A label character counts as correct when the alignment matches it (not substituted or "
              "deleted). Insertions are not attributed to a label character, so this is not AR.", ""]
        hit: Counter = Counter()
        total: Counter = Counter()
        for r in rows:
            s = r["key"][0]
            for m in MODELS:
                for op, g, _ in r[m + "_ops"]:
                    if op == "I":
                        continue
                    b = find_bin(freq[g], FREQ_BINS)
                    if m == "base":
                        total[(s, b)] += 1
                    hit[(m, s, b)] += op == "M"
        body = []
        for lo, hi in FREQ_BINS:
            b = bin_label(lo, hi) + (" (unseen)" if hi == 0 else "")
            key = bin_label(lo, hi)
            for s in S:
                body.append([b, s, total[(s, key)], pct(hit[("base", s, key)], total[(s, key)]),
                             pct(hit[("ours", s, key)], total[(s, key)])])
        L += md_table(["train frequency", "subset", "label chars", "acc base %", "acc ours %"], body)

    conf = Counter((g, p) for r in rows for op, g, p in r["ours_ops"] if op == "S")
    dels = Counter(g for r in rows for op, g, _ in r["ours_ops"] if op == "D")
    ins = Counter(p for r in rows for op, _, p in r["ours_ops"] if op == "I")
    fq = (lambda c: freq[c]) if freq is not None else (lambda c: "–")
    L += ["## 5. Most frequent substitutions of ours (label → predicted)", "",
          "Pairs that look identical are different code points (variant or compatibility forms).", ""]
    L += md_table(["label", "predicted", "code points", "count", "label train freq", "pred train freq"],
                  [[g, p, f"U+{ord(g):04X} → U+{ord(p):04X}", c, fq(g), fq(p)]
                   for (g, p), c in conf.most_common(30)])
    L += ["## 6. Most frequent deletions and insertions of ours", ""]
    L += md_table(["deleted", "count", "train freq"], [[g, c, fq(g)] for g, c in dels.most_common(15)])
    L += md_table(["inserted", "count", "train freq"], [[p, c, fq(p)] for p, c in ins.most_common(15)])
    L += ["Per-line details: `lines.csv`. Examples with images: `examples/examples.md`.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def write_lines_csv(path: Path, rows: list[dict], manifest: dict, freq) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subset", "page_id", "line_id", "gt_len", "outcome", "err_base", "err_ours",
                    "S_base", "D_base", "I_base", "S_ours", "D_ours", "I_ours",
                    "unseen_chars", "gt", "base", "ours", "diff_base", "diff_ours", "image"])
        for r in rows:
            s, pid, lid = r["key"]
            unseen = sum(1 for c in r["gt"] if freq is not None and freq[c] == 0)
            w.writerow([s, pid, lid, len(r["gt"]), r["outcome"], r["base_err"], r["ours_err"],
                        *r["base_sdi"], *r["ours_sdi"], unseen, r["gt"], r["base"], r["ours"],
                        render_diff(r["base_ops"]), render_diff(r["ours_ops"]), manifest.get(r["key"], "")])


def write_examples(out: Path, rows, manifest, crop_root: Path, per_group: int, seed: int, subsets) -> int:
    """Copy crops of sampled lines: fixed (base >= 2 errors when possible), both wrong, regressed."""
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    groups = [
        ("fixed", "Fixed by our model", lambda r: r["outcome"] == "fixed" and r["base_err"] >= 2,
         lambda r: r["outcome"] == "fixed"),
        ("both_wrong", "Both models wrong", lambda r: r["outcome"] in ("improved", "same", "worse"), None),
        ("regressed", "Broken by our model", lambda r: r["outcome"] == "regressed", None),
    ]
    L = ["# Examples", "", "Diff notation: [g→p] substitution, [-g] deletion, [+p] insertion. "
         f"Random sample, seed {seed}.", ""]
    copied = 0
    for gid, title, pick, fallback in groups:
        L += [f"## {title}", ""]
        for s in subsets:
            cand = [r for r in rows if r["key"][0] == s and pick(r)]
            if len(cand) < per_group and fallback is not None:
                cand = [r for r in rows if r["key"][0] == s and fallback(r)]
            for r in sorted(rng.sample(cand, min(per_group, len(cand))), key=lambda r: r["key"]):
                _, pid, lid = r["key"]
                name = f"{gid}_{s}_{pid}_{lid:03d}.png"
                src = crop_root / manifest[r["key"]] if r["key"] in manifest else None
                L.append(f"### {s} · {pid} · line {lid}")
                if src is not None and src.exists():
                    shutil.copyfile(src, out / name)
                    copied += 1
                    L.append(f"![{s} {pid} {lid}]({name})")
                else:
                    L.append("(crop image not found)")
                L += ["", f"- Label: {r['gt']}",
                      f"- Base ({r['base_err']} errors): {render_diff(r['base_ops'])}",
                      f"- Ours ({r['ours_err']} errors): {render_diff(r['ours_ops'])}", ""]
    (out / "examples.md").write_text("\n".join(L), encoding="utf-8")
    return copied


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", type=Path, required=True, help="predictions of the original PP-OCRv6")
    ap.add_argument("--ours", type=Path, required=True, help="predictions of the group's model")
    ap.add_argument("--split", required=True, choices=ev.ds.SPLITS)
    ap.add_argument("--pages", type=int, default=None, help="first N pages of the split")
    ap.add_argument("--subsets", nargs="+", default=["R", "H"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train-list", type=Path, default=REPO / "outputs" / "rec_data" / "v0" / "train_list.txt")
    ap.add_argument("--dict", type=Path, default=REPO / "02_code" / "configs" / "dict_m5.txt")
    ap.add_argument("--per-group", type=int, default=5, help="examples per group and subset")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    gt = ev.ground_truth(a.split, a.subsets, a.pages)
    preds = {"base": ev.load_preds(a.base), "ours": ev.load_preds(a.ours)}
    official = {m: ev.evaluate(preds[m], gt) for m in MODELS}  # also refuses missing/extra samples
    rows = analyse(gt, preds)
    check_totals(rows, official, a.subsets)

    freq = train_frequency(a.train_list)
    dict_chars = set(a.dict.read_text("utf-8").split("\n")) if a.dict.exists() else None
    manifest, crop_root = load_manifest(a.split)
    a.out.mkdir(parents=True, exist_ok=True)
    write_summary(a.out / "summary.md", a, rows, official, freq, dict_chars)
    write_lines_csv(a.out / "lines.csv", rows, manifest, freq)
    with open(a.out / "confusions.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label_char", "pred_char", "label_code", "pred_code", "count"])
        conf = Counter((g, p) for r in rows for op, g, p in r["ours_ops"] if op == "S")
        w.writerows([g, p, f"U+{ord(g):04X}", f"U+{ord(p):04X}", c] for (g, p), c in conf.most_common())
    n_img = write_examples(a.out / "examples", rows, manifest, crop_root, a.per_group, a.seed, a.subsets)
    print(f"{len(rows)} lines analysed, {n_img} example images -> {a.out}")
    for s in a.subsets:
        print(f"{s}: AR base {official['base'][s].AR:.2f}  ours {official['ours'][s].AR:.2f}")


if __name__ == "__main__":
    main()
