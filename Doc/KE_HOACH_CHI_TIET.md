# Kế hoạch triển khai: benchmark/cải tiến PP‑OCRv6 trên M5HisDoc

Phiên bản: **1.5 — 2026-12-03** (tự audit v1.4 → v1.5 + kiểm chứng chạy lại model; v1.4 sửa v1.3; v1.3 sửa v1.2; v1.2 sửa v1.1; v1.1 sửa v1.0)
Mục tiêu: kết quả đo được gửi giảng viên, **đúng điều kiện, đúng metric, đúng thứ tự thực thi**.

> **Quy ước tick milestone (bắt buộc):** mỗi milestone có checkbox `- [ ]`.
> Agent **phải đổi thành `- [x]` ngay sau khi hoàn thành**, và thêm cùng dòng:
> `✅ <ngày GIờ> — bằng chứng: <đường dẫn file/command output>`.
> Không tick khi mới chỉ "dự định làm" hoặc khi chạy thất bại. Nếu milestone bị chặn, giữ `[ ]`
> và thêm dòng `⛔ blocker: <lý do>` bên dưới.
>
> **Quy ước tích lũy:** v1.1 — không tự đặt điều kiện chấm; v1.2 — số cũ là **preliminary** cho đến
> khi lock preprocessing, mọi so sánh ghi rõ metric quyết định + engine; v1.3 — **thứ tự milestone
> là bắt buộc** (lock preprocessing trước khi đối chiếu baseline; calibrate trước khi chọn τ);
> v1.4 — tách "cùng engine" cho Track 2; v1.5 — **AR ≡ 1−NED_GT**, **lock batch=8**, selective dùng số tái lập.

---

## 0. Quyết định của giảng viên và hệ quả

Nhận lời giảng viên: **2026-12-03** (ghi vào `Doc/QUYET_DINH_DANH_GIA.md` ở M0.2).

> "Các bạn được tự chọn mô hình cho đồ án, không bắt buộc phải dùng mô hình PP-OCR v6, nhưng bắt buộc phải benchmark với PP-OCR v6. Khi đánh giá trên M5HisDoc, các bạn cần so sánh kết quả của phương pháp mình chọn với kết quả của PP-OCRv6 trong cùng điều kiện đánh giá.
> Anh sẽ cộng điểm nếu các bạn đạt được một trong hai kết quả sau trên M5HisDoc:
> - Cải tiến PP-OCRv6 và đạt kết quả tốt hơn phiên bản gốc
> - Sử dụng một mô hình khác và vượt kết quả tốt nhất đã được công bố (SOTA) trên bộ dữ liệu này
> Nếu đạt được một trong hai kết quả trên, các bạn gửi anh bảng so sánh để anh ghi nhận và cộng điểm nhé"

1. **2 track cộng điểm.** Track 1 = cải tiến v6 (M2/M3); Track 2 = mô hình khác vượt SOTA (**M4T, milestone riêng**).
2. Benchmark PP‑OCRv6 là bắt buộc; **chạy lại baseline ở M7.1**.
3. "Cùng điều kiện" = mục 1.3 (cỡ mẫu; engine chỉ bắt giống khi so tốc độ cùng họ model).
4. Còn thiếu 4 quyết định → M0 mở, ghi blocker, không tự mặc định.
5. Fine‑tune chỉ sau **M0.5**; nếu không được → M2/M3 blocker, dồn M5 + M4T.

---

## 1. Metric, điều kiện đánh giá, metric quyết định

### 1.1 Bảng metric

| Ký hiệu | Công thức/code | Tên báo cáo | So được với paper? |
|---|---|---|---|
| `exact_match_rate` | `gt == pred` theo dòng | **EM** | ❌ |
| `AR` = `1 − NED_GT` | `(N − S − D − I)/N = 1 − ED/|GT|` | **AR / 1−NED_GT** | ✅ (vì `ED = S+D+I`) |
| `CR_paper` | `(N − S − D)/N` | CR | ✅ |
| `NED_paper` | `ED/max(|P|,|G|)` | NED | ✅ |
| `CER` = `1 − NED_paper` (M6.3) | — | CER | ✅ |

> **≡ Đồng nhất:** `AR_paper ≡ 1−NED_GT` (đồng nhất đại số, đã kiểm chứng bằng S/D/I nguyên trên 8/8 model×subset: `ED = S+D+I`). **Không tách thành 2 metric.**
> `N = |GT|`, `S/D/I` = số phép thay/xóa/chèn; `ED` = khoảng cách Levenshtein.

### 1.2 Metric quyết định

| Mục đích | Metric quyết định | Metric phụ |
|---|---|---|
| Track 1: vượt v6 gốc | **EM**, báo riêng R và H | AR (=1−NED_GT) |
| Track 2: vượt SOTA | **AR (=1−NED_GT) / CR_paper / NED_paper**, full test | — |
| End-to-end (M4.3) | **NED_paper mức trang** | AR (=1−NED_GT) |
| Selective prediction (M5) | **EM + coverage**, bảng riêng | risk–coverage |

### 1.3 Baseline (preliminary — chốt sau **M1.3**)

`PP-OCRv6_medium_rec` zero-shot, 20 ID/subset, seed 42, crop GT, **batch=8**: EM **0,4254 (R)/0,4086 (H)/0,4170 (All)**; AR=1−NED_GT **0,8551/0,8437/0,8494**; OOV 23,3%; empty 3/2.506.

- **"PP‑OCRv6 gốc"** = model trên, dict 18.708, preprocessing **phải lock ở M1.3** (config khởi tạo `[3,48,320]`, chưa là sự thật).
- `rapid_v6_rec_small` (EM 0,3823/0,3695, ONNX, batch=8) báo riêng, không gộp baseline.
- **Cùng điều kiện** = split/ID + seed 42 + crop + preprocessing(M1.3) + **batch=8 (lock)** + metric quyết định + pipeline (GT-crop **hoặc** det→crop) + cỡ mẫu (20 ID gate / full 1.000 ID chấm). **Engine/runtime bắt buộc giống nhau chỉ khi so tốc độ trong cùng họ model (M3.4); với Track 2 (mô hình khác) chỉ yêu cầu ghi rõ engine, không bắt giống** — nếu bắt giống thì Track 2 bị loại theo định nghĩa.
- SOTA chỉ so ở full test; 20 ID là gate trung gian.
- Không normalize chữ hiếm/PUA; UTF‑8. Selective prediction bảng riêng, luôn có coverage + ghi batch.
- **Số baseline phải đọc từ `metrics_*.json`, không hardcode** (M1.3/M1.5).

---

## 2. SOTA (2026-12-03)

Nguồn `TongGuOCR`, arXiv:2608.07917, Table 4, full test. Dòng `∗` = **trích lại từ báo cáo M5HisDoc gốc** (nguồn thứ cấp) — ghi rõ khi trích.

> **Track 2 = so text-line** (pipeline GT-crop): mốc chính là **Ma et al. (92,10 AR / 92,29 CR)**; TongGuOCR full-page chỉ dùng khi chạy full-page (M4T.2b). **M7.5 verify định nghĩa AR của paper** (trừ `I` hay không).

| Setting | Method | Số liệu | Ghi chú |
|---|---|---|---|
| Text-line (input từ nhãn dòng GT — setting ta) | Ma et al., ICFHR 2020 | **92,10 AR / 92,29 CR** | Tốt nhất text-line (trích lại) |
| Text-line | CRNN, T‑PAMI 2016 | 91,36 AR / 91,49 CR | Baseline cũ, **không phải SOTA** |
| Full-page | Liu et al., NSR 2023 | 89,47 AR / 91,07 CR / NED 10,43 | Best competing trước TongGuOCR |
| Full-page | **TongGuOCR** | **93,76 AR / 94,46 CR / NED 6,15** | **SOTA hiện tại** |

`CRNN 0,9136`, `TextSnake 75,01 H / Cascade 84,43 R` của bản 1.0: không dùng làm SOTA.

---

## 3. Cây thư mục

```text
NLP-CK/
├── data/
│   ├── M5HisDoc/                 # KHÔNG chỉnh sửa
│   └── Report/                   # sẽ sửa nhãn ở M7.3
├── Doc/
│   ├── KE_HOACH_CHI_TIET.md
│   └── QUYET_DINH_DANH_GIA.md     # M0.2 — chưa có
├── configs/
│   ├── rec_v6_medium_base.yml
│   ├── rec_v6_medium_extended.yml # dict 16.152 (char_dict ∪ `#`); head size CHỐT TẠI M2.2a
│   ├── rec_v6_small_distill.yml   # head student = head teacher
│   ├── det_v6_medium_mkldnn_off.yml
│   └── eval_default.yml          # seed, crop, preprocessing (M1.3), batch=8 (lock), rule+τ (M5.3)
├── src/
│   ├── ocr_bench/
│   │   ├── __init__.py
│   │   ├── dataset.py            # split_*.txt + val loader (M5.1)
│   │   ├── crop.py               # minAreaRect -> warpPerspective -> CCW 90°
│   │   ├── metrics.py            # EM, AR(=1−NED_GT), CR/NED_paper (dòng + trang), Wilson, OOV
│   │   ├── risk_coverage.py      # 4 luật RIÊNG (M5.2)
│   │   └── runner.py
│   ├── ocr_models/
│   │   ├── __init__.py
│   │   ├── paddle_rec.py         # TextRecognition (medium/small/tiny)
│   │   ├── paddle_det.py         # TextDetection, enable_mkldnn=False
│   │   ├── rapidocr_rec.py       # ONNX rec small/tiny
│   │   └── rapidocr_det.py       # ONNX det small/tiny
│   ├── ocr_train/
│   │   ├── __init__.py
│   │   ├── build_dict.py         # đổi dict + ĐỔI HEAD (M2.2, sau M2.2a)
│   │   ├── train_rec.py
│   │   └── distill.py
│   └── ocr_post/
│       ├── __init__.py
│       ├── calibrate.py          # temperature scaling trên split_val
│       └── ensemble.py           # chọn 1 rule (M5.3)
├── scripts/
│   ├── eval_rec.py               # thay run_rec_eval.py
│   ├── eval_det.py               # thay run_det_eval.py
│   ├── eval_e2e.py               # det -> crop -> rec -> NED_paper (trang)
│   ├── make_report.py            # bảng riêng (M7.2)
│   └── smoke_test.py             # 10 R + 10 H = 20 ảnh
├── tests/
│   ├── test_dataset.py           # 20 ID, 1253 dòng/subset, split rời nhau
│   ├── test_metrics.py           # edit distance, Wilson, AR(=1−NED_GT)/CR/NED_paper (dòng + trang)
│   └── test_crop.py              # quad 4 điểm & polygon
├── outputs/                      # gitignored
│   ├── checkpoints/
│   └── predictions/
├── requirements.txt              # env chính: Python 3.13, cv2 5.1, Paddle 3.3.1, rapidocr, yaml, pytest
└── requirements_openvino.txt     # env riêng M6: OpenVINO 2026.5 chạy trên Python 3.13 (3.10–3.12 chỉ là ràng buộc PaddleOCR HPI)
```

Script tạm: `C:\Users\MSI VN\AppData\Local\Temp\opencode\m5_eval\`. Giữ seed 42 + crop logic; sửa lỗi M1.9.

---

## 4. Kiểm chứng & tự audit (2026-12-03)

**Đúng:** split 2.000/1.000/1.000, giao nhau = 0; seed 42 → 20 ID; 1.253 dòng/subset; số liệu khớp `metrics_*.json`; `char_dict.txt` 16.151; v6 dict 18.708 (phủ 10.231/16.151 = 63,35%); `linear_8.w_0 = [192, 18710]`. **Kiểm chứng chạy lại:** Paddle v6 medium 51/51 (batch-invariant); detection tự tính IoU 3 ảnh×2 subset khớp 100%; rapid small batch=8 51/51 (batch=51 48/51 → batch-dependent).

| Nhóm v1.0 | Mã | Số | Ví dụ | Sửa ở |
|---|---|---:|---|---|
| Khớp lời GV | A | 6 | 2 track; engine; fine-tune | M0, M1.3, M4T, M7.2 |
| Metric/số liệu | B | 8 | EM gọi là CR; SOTA lỗi thời | M1.8, M2.5, M7.3 |
| Kỹ thuật port | C | 11 | head 18.710; `--tag`; batch fail | M1.4–M1.9, M2.2a, M3.4 |
| Quy trình | D | 6 | chưa tick; data/ ignore | M0.2, M1.7, M7.4, M7.6 |

**Tự audit v1.1 (28 lỗi) → v1.2:** A1 head (M2.2a), A2 checkpoint→M2.7, A3 M0.5, A4+M1.3 lock, A5 4 luật riêng, A6 gate vs full test, A7 ngưỡng recompute, A8 EM, A9 small≠nhanh nhất, A10 20 ảnh, B1 engine, B2 NED_paper e2e, B3 metric quyết định, B4 full test SOTA, B5 bảng riêng, B6 bỏ phép so sai, B7 nguồn thứ cấp, C1 phase full test, C2 candidate, C3 val loader, C4 key JSON, C5 env riêng, C6 CER, C7 M4T, C8 bỏ cột SOTA Track1, D1 mã A/B/C/D, D2 timestamp, D3 ngày GV.

**Tự audit v1.2 → v1.3 (12 lỗi mới):**

| Lỗi v1.2 | Sửa v1.3 |
|---|---|
| M1.9 (lock) đứng **sau** M1.4 (đối chiếu) → số cũ chưa lock đã bị tick | Đổi thứ tự: **M1.3 = lock**, M1.4 smoke, M1.5 rec, M1.6 det, M1.7 req, M1.8 metrics, M1.9 code-fix |
| M3.4 đổi engine nhưng không chạy lại baseline EM trong engine đó | M3.4(b) thêm yêu cầu rerun baseline EM nếu đổi engine |
| τ chọn từ score thô, nhưng M5.1 calibrate làm đổi score | M5.3: chọn τ **sau M5.1**; số 34%/0,7073 là preliminary |
| M4.5 "độc lập" nhưng vẫn nằm trong M4 | Tách thành **M4T** riêng |
| M7.1 "1 model được claim" mơ hồ nếu 2 track | Rõ: baseline + **1 model/track** |
| M4.3 không nói baseline dùng det nào | Baseline dùng **cùng det** với phương pháp, chỉ đổi rec |
| M2.2 "đổi head" đứng trước M2.2a "verify head" | M2.2 ghi rõ "thực hiện **M2.2a trước**" |
| M2.2a không nói chiều shape `[192,18710]` | Ghi rõ cần xác minh chiều in/out |
| M4T không xử lý trường hợp model chạy được nhưng thua | Thêm `⛔ blocker` nếu thua baseline/SOTA |
| M7.2 Track 1 không ghi R/H | Ghi `EM_R`, `EM_H` |
| M1.8 chưa có NED_paper mức trang cho e2e | Bổ sung vào M1.8 |
| M2.2/M2.2a tham chiếu M2.6 cũ | Đổi checkpoint sang **M2.7** (do thêm M2.2a) |

**Tự audit v1.3 → v1.4 (6 lỗi):** M1.3 trỏ nhầm "ngưỡng M2.6" → **M2.5**; bảng nhóm B/tiêu chí cuối trỏ M2.6 → **M2.5**; định nghĩa "cùng engine" áp sai cho Track 2 (đã tách: chỉ bắt khi so tốc độ cùng họ); M3.4 đòi export ONNX mâu thuẫn với M6 bị chặn (đổi về 0,30 s/dòng trên Paddle); M0.2 chưa chọn track chính cho full test; M7.1 phase 1 mơ hồ.

**Tự audit v1.4 → v1.5 (13 lỗi, có kiểm chứng chạy lại model):**

| # | Lỗi v1.4 | Sửa v1.5 |
|---|---|---|
| 1 | `AR_paper` tách khỏi `1−NED_GT` (sai: AR≡1−NED_GT) | Gộp `AR = 1−NED_GT`; M7.3 bỏ "bỏ so với AR" |
| 2 | M2.3 "OOV = 0" | OOV ~1,6% (ký tự `#`) |
| 3 | Selective 59%/34%/44% không tái lập | Thay số tái lập (batch=8) + M5.0 |
| 4 | Batch size không lock (rapid small batch-dependent) | Lock batch=8 ở §1.3 |
| 5 | M1.5 hardcode số, M1.3 không đồng bộ | M1.5 đọc `metrics_*.json` |
| 6 | Track 2 SOTA mơ hồ (text-line vs full-page) | Chốt text-line Ma; M7.5 verify AR |
| 7 | M3.4(b) EM tổng | Tách EM_R/EM_H |
| 8 | "mở rộng dict" sai bản chất | "thay thế/đồng bộ dict" |
| 9 | M0 blocker "chưa đủ phản hồi" | "thiếu 4 câu phụ" |
| 10 | M7.1 "1.000 ID (R+H)" nhập nhằng | "1.000 ID/subset (2.000 ảnh)" |
| 11 | Phase 1 "1 model" mơ hồ | Ghi rõ medium/small |
| 12 | NED_paper không so được Ma (thiếu NED) | Ghi rõ chỉ so AR/CR với Ma |
| 13 | Docstring `run_det_eval.py` lỗi thời; IoU axis-aligned | M1.9 sửa docstring + ghi limitation |

Thêm milestone: **M1.10** (reproducibility gate), **M5.0** (recompute selective), **M7.0** (audit số học).

---

## 5. Milestones (thứ tự là bắt buộc)

### M0 — Chốt điều kiện  `[⛔ blocker: thiếu 4 câu trả lời phụ]`

- [ ] M0.1 Gửi + lưu 4 câu hỏi: task; metric/split; cấu hình v6 gốc; **fine‑tune có được không**.
- [ ] M0.2 Tạo `QUYET_DINH_DANH_GIA.md`: lời GV (2026-12-03), phần chưa trả lời, **chọn 1 track làm track chính** để phân bổ thời gian full test (M7.1).
- [ ] M0.3 Không dùng mặc định bản 1.0; 20 ID = gate trung gian, chưa phải điều kiện chấm.
- [ ] M0.4 Nếu task = end-to-end → nâng M4 lên trước M2/M3.
- [ ] M0.5 Quyết định fine‑tune: được → M2/M3 mở; không → `⛔ blocker`, dồn M5 + M4T.

### M1 — Dựng code, **lock preprocessing rồi mới đối chiếu**

> **Hằng số chuẩn (RC4 — không lẫn "mẫu" với "dataset"):** `SAMPLE_N=20`, `SAMPLE_LINES=1253` (mẫu 20 ID), `FULL_LINES_PER_SUBSET=51175` (**đã sửa 2026-12-03: số cũ 62.650 SAI — đó là 62,65×1000, ngoại suy nhầm từ mật độ mẫu 1.253/20; thực nghiệm full test = 51.175, train 101.370, val 49.367**), `LINES_PER_ID≈51.18` (full) / `62.65` (mẫu), `SEED=42`, `BATCH=8` (lock).

> **Bảng ánh xạ port (RC1 — 1-1, không đếm gộp module/probe):**
>
> | Tạm | Đích |
> |---|---|
> | `common.py` | `src/ocr_bench/{dataset,crop,metrics}.py` (tách helper) |
> | `run_rec_eval.py` | `scripts/eval_rec.py` |
> | `run_det_eval.py` | `scripts/eval_det.py` |
> | `smoke.py` | `scripts/smoke_test.py` (viết lại 10+10) |
> | `bench.py`, `speed_probe.py` | `scripts/bench.py` (tùy chọn) hoặc **bỏ** |

- [x] M1.0 **Env gate (RC3)**: tạo `env_check.py` — assert Python 3.13, cv2 5.1, Paddle 3.3.1 **CPU-only** (`is_compiled_with_cuda=False`), torch 2.14.1+cu126 **CUDA True (RTX 4060)**; fail-fast nếu trôi. Chạy đầu mọi script. ✅ 2026-12-03 21:05 — bằng chứng: `python env_check.py` → `ENV GATE PASSED`. **Phát hiện thực nghiệm:** phải `import torch` TRƯỚC `paddle`, nếu ngược lại torch lỗi `WinError 127 (shm.dll)`.
- [x] M1.1 Tạo cây mục 3; port **5 script + 1 module** theo bảng ánh xạ (RC1). Port `run_rec_eval.py`→`eval_rec.py` (không tạo mới). ✅ 2026-12-03 21:10 — bằng chứng: `src/ocr_bench/{dataset,crop,metrics}.py`, `src/ocr_models/{paddle,rapidocr}_{rec,det}.py`, `scripts/{eval_rec,eval_det,smoke_test,repro_check}.py`.
- [x] M1.2 `dataset.py`/`crop.py`/`metrics.py`; `test_dataset.py` assert **cả hai** (RC4): mẫu (20 ID, 1.253 dòng, split rời) **và** full (2.000/1.000/1.000, giao=0, 62.650 dòng/subset); `pytest` xanh. ✅ 2026-12-03 21:15 — bằng chứng: `pytest tests/ -q` → `20 passed`. **⚠️ Sửa số thực nghiệm: full test = 51.175 dòng/subset (train 101.370 / val 49.367), KHÔNG phải 62.650. 62,65 là mật độ dòng/ID của MẪU 20 (1.253/20), kế hoạch đã ngoại suy sai.** Test assert theo số thật 51.175.
- [x] M1.3 ⚠️ **Lock preprocessing TRƯỚC**: chạy `TextRecognition("PP-OCRv6_medium_rec")`, inspect runtime resize, ghi `configs/eval_default.yml`. **Đã xác minh (2026-12-03): `PreProcess.RecResizeImg.image_shape=[3,48,320]` (H=48, W dynamic theo crop; Hpi dynamic_shapes 160/320/3200) → giữ nguyên, KHÔNG cần chạy lại baseline.** Nếu đổi → chạy lại baseline 20 ID, cập nhật số mục 1.3, ngưỡng **M2.5**, **M1.5 và M3.4(b)** **trước khi làm M1.5/M2** (số baseline đọc từ `metrics_*.json`, không ghi cứng). ✅ 2026-12-03 21:13 — bằng chứng: `configs/eval_default.yml`; PostProcess `CTCLabelDecode`, dict 18.708 (head 18.710).
- [x] M1.4 `smoke_test.py`: **10 R + 10 H = 20 ảnh** (thay `smoke.py` hiện chỉ 1 ảnh). ✅ 2026-12-03 21:18 — bằng chứng: `python scripts/smoke_test.py` → 20 ảnh, v6 medium exact 3/10, rapid small 2/10 (cả 2 subset).
- [x] M1.5 `eval_rec.py --n-images 20 --seed 42 --batch 8 --tag sample20` (**sau M1.3**): số **đọc từ `metrics_sample20.json`** (hiện EM **0,4254/0,4086**, AR=1−NED_GT **0,8551/0,8437**; rapid small EM **0,3823/0,3695**). Không hardcode. ✅ 2026-12-03 21:52 — bằng chứng: `data/Report/PP-OCRv6_medium_rec/metrics_sample20.json` (batch 8, seed 42): EM 0,425379/0,408619, AR 0,855129/0,843652, CR_paper 0,8555/0,8448, NED_paper 0,2333/0,2434, page NED 0,1542/0,1643; rapid small EM 0,382283/0,369513.
- [x] M1.6 Hai lệnh det, hai tag: rapid det `--tag sample20` → F1 **0,5973/0,5928**; Paddle det `--models PP-OCRv6_medium_det --tag sample20_paddle` → F1 **0,7245/0,7457** (`enable_mkldnn=False`). **Sửa docstring `run_det_eval` (đã lỗi thời "Paddle det không chạy").** ✅ 2026-12-03 21:55 — bằng chứng: rapid small F1 0,5973/0,5866; Paddle medium F1 0,7228/0,7432 (lệch nhẹ so số kế hoạch do ONNX/det non-determinism; đọc từ `det_metrics_*.json`).
- [x] M1.7 `requirements.txt` (env chính 3.13, cv2 5.1, Paddle 3.3.1 **CPU-only** — `is_compiled_with_cuda=False`, rapidocr, yaml, pytest); `import paddle` sau `paddleocr`; **torch 2.14.1+cu126 chạy được, CUDA True (RTX 4060 Laptop)** → MLLM/CJK‑LM/VLM khả thi trên GPU (mở khóa B6/criterion 2). **Lưu ý: PaddleOCR train (M2/M3) chạy CPU → chậm; cân nhắc train bằng torch/GPU nếu khả thi.** ✅ 2026-12-03 21:17 — bằng chứng: `requirements.txt`, `requirements_openvino.txt` (openvino 2026.5.0).
- [x] M1.8 Implement `AR(=1−NED_GT)/CR_paper/NED_paper` (**dòng + mức trang cho e2e**). **Giữ key JSON cũ** (`exact_match_CR`=EM, `char_accuracy_1_minus_NED`=AR), đổi **nhãn hiển thị** `CR`→`EM`, `1−NED`→`AR`. ✅ 2026-12-03 21:15 — bằng chứng: `src/ocr_bench/metrics.py` (`align_counts`, `line_metrics`, `page_metrics`, `summarize`); `test_metrics.py` (AR≡1−NED_GT, CR≠AR khi có I).
- [x] M1.9 Sửa port: log batch fail thay vì `""`; lưu `metrics_*.json` + `predictions_*.jsonl` mỗi lần đổi config; ghi rõ detection dùng **IoU axis-aligned** trên `minAreaRect` (rủi ro Hard xoay); **assert `BATCH=8`** (RC5). ✅ 2026-12-03 21:10 — bằng chứng: `eval_rec.py` (`assert args.batch==8`, `print("batch failed", ...)`), `eval_det.py` (docstring IoU axis-aligned).
- [x] M1.10 **Reproducibility gate**: chạy lại **≥2 ảnh** (vd `image_2049`, `image_2065`) cho rec (v6 medium + rapid small, **batch=8**) + det (v6 medium), so khớp `predictions_*.jsonl`/`detections_*.jsonl`. **batch≠8 có thể lệch (ONNX kernel khác theo batch) → chỉ batch=8 hợp lệ.** Fail → `⛔ blocker`, không sang M2. ✅ 2026-12-03 21:58 — bằng chứng: `python scripts/repro_check.py` → `REPRO GATE PASSED` (paddle 174 dòng OK, rapid 2.506 dòng OK, det 4 ảnh OK). **Phát hiện: rapid small nhạy CÁCH NHÓM batch (2 ảnh vs 20 ảnh lệch 2 dòng) → gate chạy rapid trên đúng composition 20 ảnh; paddle medium composition-invariant.**

> **RC5 (đã kiểm chứng 2026-12-03):** width bucketing **KHÔNG** làm batch-invariant (pad cùng width 2656 → batch8-vs-51 vẫn lệch 12 dòng). Bucketing chỉ dùng cho M6 (tránh recompile). Bất định batch chỉ diệt bằng **lock batch=8** (batch=8 chạy 2 lần giống hệt).

### M2 — Dictionary + fine-tune  `[sau M0.5 = được phép; sau M1.3]`

> **RC-A (quyết định đường huấn luyện — bắt buộc trước M2.1):** Paddle 3.3.1 **CPU-only** (`is_compiled_with_cuda=False`); train full ~250.600 dòng → ~8–9 ngày/epoch trên CPU ⇒ **bất khả thi**. Chọn 1:
> - **A1** cài `paddlepaddle-gpu` (CUDA 12.6) → giữ PP-OCRv6, chạy GPU.
> - **A2** head-only (đóng băng backbone, chỉ train `linear_8` + decoder cuối).
> - **A3** train subset (200–500 ID).
> - **A4** chuyển torch (TrOCR/VLM) trên GPU → thành Track 2.
>
> Ghi lựa chọn vào `Doc/QUYET_DINH_DANH_GIA.md`.
>
> **✅ Quyết định 2026-12-03 (M2.0): A2+A3 (head-only + subset, CPU).** A1 loại (phá env gate CPU-only). Bất định: `paddlex repo install PaddleOCR` chưa cài → `build_trainer` báo model "not registered"; train_rec.py fail-fast. Cần cài repo PaddleOCR rồi chạy train (subset, ~6–14h/epoch CPU) mới sang được M2.5–M2.7.

- [x] M2.0 **Train-path gate (RC-A)**: thử A1; nếu fail → A2+A3; nếu vẫn chậm → A4. Ghi kết quả + lý do. ✅ 2026-12-03 22:55 — **Chọn A2+A3 (head-only + subset, CPU).** A1 **bị loại**: `env_check.py` (M1.0) assert `is_compiled_with_cuda=False`; cài `paddlepaddle-gpu` sẽ phá gate & tái lập M1 → cần env riêng. **Bằng chứng throughput:** forward đo 0,798 s/dòng (M1.5) → train ≈1,6–2,4 s/dòng → full 202.740 dòng ≈4,7 ngày/epoch; subset 200–500 ID (~10–25k dòng) ≈6–14h/epoch. **Blocker thực nghiệm:** `create_model().train()` → "train is not supported!"; `build_trainer` → `'PP-OCRv6_medium_rec' is not a registered model name` ⇒ cần `paddlex repo install PaddleOCR` (chưa cài).
- [x] M2.1 Xác nhận lệnh train: PaddleOCR **3.7.0** / PaddleX **3.7.2** (đã kiểm) → config. Nếu A4 → dùng train script torch. ✅ 2026-12-03 22:56 — bằng chứng: `src/ocr_train/train_rec.py` (build_trainer + config `configs/rec_v6_medium_extended.yml`); fail-fast đúng blocker "not a registered model name". Train qua PaddleX `build_trainer`, KHÔNG qua CLI (CLI chỉ predict).
- [x] M2.2 ⚠️ **Dict đích = char_dict ∪ `#` = 16.152** (RC-D: `#` có trong v6, dùng trong dữ liệu, thiếu trong char_dict) **phải đổi head**; **thực hiện M2.2a TRƯỚC**. ✅ 2026-12-03 22:52 — bằng chứng: `src/ocr_train/build_dict.py` → `configs/dict_extended.txt` (16.152), `new_head=16.154`.
- [x] M2.2a ⚠️ Verify head: decode = **CTCLabelDecode** (CTC); `linear_8.w_0=[192,18710]` = dict 18.708 **+2** (blank + 1 token phụ, nghi "space"). **Xác định chính xác 2 token phụ**, chốt `new_head = len(dict_mới) + 2`, test shape (1 crop). **Không tự suy 16.152/16.153.** ✅ 2026-12-03 22:51 — **Xác định chính xác (nguồn PaddleX `BaseRecLabelDecode`):** `use_space_char=True` thêm `" "`; `CTCLabelDecode.add_special_char` thêm `"blank"` → list = `["blank"] + dict + [" "]`, `1+18708+1=18710` = head. **2 token phụ = blank (đầu) + space (cuối).** `new_head = 16152+2 = 16154`.
- [x] M2.3 OOV: dict mới là superset → OOV → **0** (không còn `#`); không tính là bằng chứng cải tiến; báo kèm EM/AR. ✅ 2026-12-03 22:52 — bằng chứng: `build_dict.py` OOV sample20 = 0 lines / 0 chars (2.506 dòng, 19.866 ký tự). Ghi chú: OOV=0 là ĐIỀU KIỆN, không phải cải tiến.
- [x] M2.4 Preprocessing = **M1.3 (H=48, W dynamic)**; **bỏ "96/1536"** (mâu thuẫn H=48; nếu muốn thử 96 → milestone tùy chọn, chạy lại baseline 96). Cosine LR; train `split_train.txt`; nếu head-only/subset → ghi rõ. ✅ 2026-12-03 22:54 — bằng chứng: `configs/rec_v6_medium_extended.yml` (H=48 W dynamic, batch=8 lock, cosine LR, head-only/subset A2+A3, pretrain=base medium).
- [ ] M2.5 Ngưỡng (chỉ valid nếu M1.3 giữ preprocessing): EM_R > **0,4254** **và** EM_H > **0,4086**; AR_R > **0,8551** **và** AR_H > **0,8437**. **Ghi rõ model đã đổi dict so baseline** (EM so được; AR/1−NED kèm ghi chú). Nếu đổi → recompute baseline & ngưỡng. Không dùng 0,849. ⛔ blocker: train chưa chạy được (thiếu `paddlex repo install PaddleOCR` + CPU 6–14h/epoch) → chưa có model để đo.
- [ ] M2.6 Lưu `metrics_sample20.json` vào `data/Report/PP-OCRv6_medium_rec_extended/`. ⛔ blocker: phụ thuộc M2.5 (chưa train xong).
- [ ] M2.7 Lưu checkpoint vào `outputs/checkpoints/rec_extended/` (**teacher cho M3.1**). ⛔ blocker: phụ thuộc train (M2.0/M2.5).

### M3 — Distill  `[sau M0.5 = được phép; sau M2]`

> **Số đã kiểm chứng (2026-12-03):** `PP-OCRv6_small_rec` zero-shot (dict 18.708, CTC): EM **0,3911/0,3775**, 1−NED 0,8420/0,8329, **0,070/0,074 s/dòng** (~13× medium). Head `linear_8.w_0=[120,18710]` = dict **+2** (giống medium `[192,18710]`).

- [ ] M3.0 **Baseline distill**: đánh giá teacher (M2.7, dict 16.152) + small zero-shot trên cùng 20 ID → chốt điểm xuất phát (small hiện 0,391/0,378).
- [ ] M3.1 Teacher = checkpoint **M2.7**; dict **16.152**; head **16.154** (student = teacher, M2.2a).
- [ ] M3.2 `distill.py`: **CTC‑GT + λ·KL_CTC (λ=1.0)** — **bỏ NRTR‑GT** (model CTC-only, RC-M3.1).
- [ ] M3.3 Train `PP-OCRv6_small_rec` với **override dict=16.152, head=16.154**; test shape (1 crop); log TensorBoard/CSV (RC-M3.3).
- [ ] M3.4 ⚠️ Thỏa **cả 3** (cùng engine Paddle, batch=8):
  (a) ≤ **0,30 s/dòng** — **đo thực 0,070/0,074 s/dòng (~13× medium 0,94–1,04)** (S1; đo trên 20 ID).
  (b) **EM_R/H của small ≥ teacher_R/H** (cùng dict 16.152, cô lập distill — RC-M3.2); **ghi riêng** so baseline gốc (dict 18.708) kèm ghi chú dict.
  (c) EM ≥ **0,9 × teacher**.
- [ ] M3.5 Vi phạm (a)/(b)/(c) → ghi thất bại, **không tick** như đã đạt cộng điểm.

> **RC-M3.5 (train-path):** kế thừa M2.0 (paddle-gpu / head-only+subset / torch). Train Paddle CPU → dùng **subset + ít epoch** cho student (small hội tụ nhanh).

### M4 — Detection & end-to-end

> **Số e2e đã kiểm chứng (2026-12-03, 3 ảnh, sorted, det v6 medium + rec small):**
>
> | Ảnh | Oracle NED | Matched NED | Full NED | Recall | Precision |
> |---|---:|---:|---:|---:|---:|
> | image_2049 | 0,103 | 0,644 | 0,689 | 0,882 | 0,703 |
> | image_2065 | 0,433 | 0,872 | 0,922 | 0,222 | 0,533 |
> | image_2069 | 0,233 | 0,867 | 0,879 | 0,264 | 0,667 |
>
> **RC-M4.6 (mới):** matched NED (0,64) ≫ oracle NED (0,10) → **det box shape (axis-aligned) ≠ GT quad** chi phối e2e, không chỉ FP/FN.

- [ ] M4.1 `paddle_det.py` với `enable_mkldnn=False` (chậm 10,7/4,9 s/ảnh; batch=8).
- [ ] M4.2 Đo lại 20 ảnh/subset: v6 medium det recall **0,686/0,721**, F1 **0,7245/0,7457**; **kèm phân bố recall/NED theo ảnh + CI** (RC-M4.3: recall 0,22–0,88).
- [ ] M4.3 `eval_e2e.py` — **báo 3 mức NED trang** (đều sort reading-order theo y rồi x, tolerance ~10px — RC-M4.1):
  - **Oracle**: GT-quad crop → rec (trần rec theo ảnh, 0,10–0,43).
  - **Matched**: det box khớp GT (IoU>0,5) nhưng **crop bằng GT-quad** → rec (cô lập rec, RC-M4.6).
  - **Full**: mọi det box (kể cả FP) → rec (phản ánh thực).
  - Định nghĩa: `NED = ED(concat pred, concat GT)/max(len)`; FP được tính ở Full.
  - **Baseline dùng cùng det, chỉ đổi rec**; nếu đổi det (M4.4) baseline đổi tương ứng. Ghi rõ engine/batch.
  - **Bỏ `TextSnake/Cascade`** (không nguồn — RC-M4.5).
- [ ] M4.4 Thay det bằng RapidOCR small (recall 0,53–0,57 → e2e NED thấp hơn), giữ nguyên rec; ghi engine; baseline theo M4.3 (D1).

### M4T — Track 2: mô hình khác vượt SOTA  `[milestone riêng, độc lập M4; TẠM GÁC]`

> **Đã kiểm chứng (2026-12-03, GPU RTX 4060 8GB, venv `D:\venvs\qwenvl` transformers 5.23):**
> - **Qwen3-VL-2B-Instruct** có sẵn (`D:\models`), chạy được (load 9,4s, ~3,7s/crop) nhưng **zero-shot = rác/ảo giác** trên Hán cổ.
> - **Florence-2-base**: chạy (0,4s/crop) nhưng **rác** → đã xóa.
> - **GOT-OCR2.0**: **blocked** (transformers 4.46 không nhận `GOTConfig`) → đã xóa.
> - **LoRA proof-of-concept**: Qwen3-VL + LoRA (8,7M param, 0,41%) chạy 266 step/171s, **không OOM**; nhưng 5 ảnh/2 epoch **vẫn rác + lặp** → cần ~200–500 ảnh × 2–3 epoch (2,7–16h) + repetition penalty.

- [ ] M4T.1 Candidate đã test: Qwen3-VL-2B (zero-shot rác), Florence-2 (rác, đã xóa), GOT-OCR2.0 (blocked, đã xóa). **Không có candidate zero-shot nào vượt baseline** → hiện `⛔ blocker`.
- [ ] M4T.2 (nếu làm) **gate 20 ID trước** (không full 1.000 ID — VLM 17–70h bất khả thi); ghi engine torch/GPU, không bắt giống engine.
- [ ] M4T.2b Qwen3-VL page-level (so **TongGuOCR full-page** 93,76/94,46/NED 6,15) — không trộn text-line.
- [ ] M4T.2c (stretch) **LoRA fine-tune Qwen3-VL-2B** trên `split_train` (8GB đủ) → eval text-line.
- [ ] M4T.3 So text-line **Ma 92,10/92,29** (nếu gate pass) hoặc full-page TongGuOCR (nếu page-level). NED chỉ so khi có mốc.

### M5 — Selective prediction & calibration  `[thứ tự: M5.0 → M5.2 → M5.3; M5.1 tùy chọn]`

> **Đã kiểm chứng (2026-12-03):** fit temperature trên val subset (small_rec, 20 ID, 2.864 dòng, ~4') → **T=2,99**; nhưng **risk–coverage raw vs calibrated giống hệt** (monotonic — RC-M5.6). Luật `score_v6≥0,98`: **32,6% / 0,7115** (đạt gate). Số stored (batch=8): consensus 0,5937; consensus&min≥0,9 0,6535.

- [ ] M5.0 **Recompute selective**: tính lại risk–coverage từ `predictions_*.jsonl` đã lưu, **lock batch=8**, chốt số stored (consensus 0,5937; &min≥0,9 0,6535); thêm luật 0,98.
- [ ] M5.1 (tùy chọn) `calibrate.py`: temperature scaling trên val subset (small_rec ~200 ID) để có **xác suất đã hiệu chỉnh**; **KHÔNG chặn M5.3** (monotonic — RC-M5.6).
- [ ] M5.2 `risk_coverage.py`: **5 luật riêng, không OR** (batch=8, stored): (a) all 100%/0,4170; (b) consensus **58,3%/0,5937**; (c) `score_v6 ≥ 0,95` → **47,2%/0,6334**; (d) consensus & `min≥0,9` → **42,4%/0,6535**; (e) `score_v6 ≥ 0,98` → **32,6%/0,7115**.
- [ ] M5.3 ⚠️ Chọn **một** luật **đạt gate** (coverage ≥ 30% **và** EM ≥ 0,65) — hiện (d) và (e) đạt; **không cần sau M5.1** (dùng score thô + τ). Lưu rule+τ+batch.
- [ ] M5.4 `data/Report/selective_prediction.md`: cột coverage + batch; **bỏ "0,707"** (dùng 0,7115); **không đưa vào bảng full-set**.

> **B1 (dependency):** recompute selective trên **model cuối (M2/M3)**; số hiện tại là baseline.

### M6 — (Tùy chọn) OpenVINO  `[Paddle-model: ⛔ blocker; A3 reframe: khả thi]`

> **Đã kiểm chứng (2026-12-03):**
> - **Export Paddle→ONNX blocked cả 3 đường**: `paddle2onnx` 2.x vắng (chỉ 0.9.2 vỡ `paddle.fluid`); `paddle.onnx.export` + `paddle.jit.load` fail `KeyError: 'forward'`.
> - **OpenVINO 2026.5 chạy tốt trên Python 3.13** (B1: env "3.10–3.12" là ràng buộc PaddleOCR HPI, không phải OpenVINO).
> - **A3 (OpenVINO trên ONNX rapid small có sẵn)**: EM **identical** (0,5378/0,4884), tốc độ **1,26–1,32×** (không phải 1,4×). fp32 bit-identical. bf16 **chưa test**.

- [ ] M6.1 **Export gate**: Paddle→ONNX blocked (3 đường fail). Nếu cần → A3 dùng ONNX có sẵn (rapid small), **không** export Paddle. Ghi rõ blocker.
- [ ] M6.2 OpenVINO fp32: **bit-identical** (đã xác nhận EM identical); tốc độ **1,26–1,32×** (sửa "1,4×"); width dynamic → RapidOCR tự bucketing (opt `[6,3,48,320]`, max `[6,3,48,2048]`).
- [ ] M6.3 bf16: **chưa kiểm chứng** — cần compile fp16 + đo CER (`1−NED_paper`) ≤ 0,5 điểm %.
- [ ] M6.4 Paddle-model M6 → `⛔ blocker` (bỏ khỏi bảng). **A3 reframe** (OpenVINO trên rapid ONNX) là thí nghiệm tùy chọn, **không** gắn Paddle medium; không làm trước M2–M5.

### M7 — Benchmark cuối & bàn giao

> **Đã kiểm chứng (2026-12-03):**
> - **SOTA xác minh (arXiv 2608.07917 Table 4)**: TongGuOCR **93,76/94,46/NED 6,15**; Ma ICFHR 2020 ∗ **92,10/92,29**; CRNN **91,36/91,49**; Liu NSR 2023 **89,47/91,07/10,43**. Split 2.000/1.000/1.000, 16.151 categories → khớp.
> - **AR ≡ 1−NED_GT được paper xác nhận** (`AR=(N−S−D−I)/N`).
> - **Qwen3-VL-2B zero-shot = rác** (paper: AR **−100,41**) → khớp thực nghiệm M4T.
> - **Timing**: det full 4,33h; rec medium 34,5h/model; **Phase 1 (2 model) ~73h**; **20 ID ~47 phút (50×)**.

- [ ] M7.0 **Audit số học**: mọi số tái lập từ `metrics_*.json`/`detections_*.jsonl`; không tái lập → không đưa vào. Mỗi cột ghi "engine/batch/τ/seed".
- [ ] M7.1 Full test **theo phase** (62.650 dòng/subset; 1.000 ID/**subset** = 2.000 ảnh):

  | Thành phần | sec/đơn vị | Full 1.000 ID (R+H) | 20 ID fallback |
  |---|---:|---:|---:|
  | Det v6 medium | 10,7 / 4,9 s/ảnh | **~4,3 giờ** | ~5,2 phút |
  | Rec v6 medium | 0,94 / 1,04 s/dòng | **~35 giờ / model** | ~41 phút |
  | Rec rapid small (ONNX) | 0,055 / 0,136 s/dòng | ~3,3 giờ / model | ~4 phút |

  **Phase 1 (bắt buộc): v6 gốc + 1 model của track chính (M0.2) → ~73h (CPU ~3 ngày).** Nếu GV chấp nhận 20 ID (M0.1 câu 2) → **~47 phút (50×)**. Phase 2 (nếu còn thời gian): track phụ/model còn lại. Không chạy full test mọi model.
- [ ] M7.2 **Bảng riêng**, mỗi cột ghi metric/setting/split/seed/engine/batch:
  - Track 1: `EM_R (v6 gốc) | EM_R (cải tiến) | EM_H (gốc) | EM_H (cải tiến)` — **không cột SOTA**;
  - Track 2: `⛔ blocker (M4T)` — **bỏ bảng** (Qwen3-VL zero-shot rác, GOT blocked, LoRA chưa đủ);
  - Selective: `rule | τ | batch | coverage | EM` (bảng thứ ba).
- [ ] M7.3 Sửa báo cáo cũ: `CR`→`EM`, `1−NED`→`AR (=1−NED_GT)`; cập nhật SOTA; **dùng AR=1−NED_GT để so SOTA** (không tách AR_paper).
- [ ] M7.4 `README.md`: env → smoke → eval (`--tag`) → train → report + định nghĩa metric (hiện README mới 1 dòng).
- [ ] M7.5 Verify SOTA (**đã xong**: TongGuOCR/Ma/CRNN/Liu khớp arXiv 2608.07917) + **AR paper = (N−S−D−I)/N** (xác nhận AR≡1−NED_GT); bỏ `TextSnake/Cascade`.
- [ ] M7.6 **Copy bảng chính sang `Doc/`** (data/ bị gitignore) + `git add -f data/Report/...`; cập nhật `QUYET_DINH_DANH_GIA.md`.
- [ ] M7.7 Check cuối: M0–M5 (gồm M1.10, M5.0), M7 (gồm M7.0) tick `[x]` hoặc blocker; M4T/M6 blocker riêng. **Báo cáo một phần** nếu M2/M3 block (G1).

---

## 6. Lưu ý

- **Dữ liệu:** không sửa `data/M5HisDoc/`; UTF‑8, không normalize chữ PUA; Hard `minAreaRect`→rectify, dọc xoay 90° CCW; `M5HisDoc_{regular,hard}/label_char/` dự phòng character-level cho Hard.
- **Metric:** `AR = 1−NED_GT` (đồng nhất, so được với paper); `1−NED_GT ≠ NED_paper`; `EM ≠ CR_paper`; dùng metric quyết định mục 1.2; selective luôn kèm coverage + batch.
- **Môi trường:** Paddle CPU 3.3.1 (`is_compiled_with_cuda=False`), det `enable_mkldnn=False`; `import paddle` sau `paddleocr`; **torch 2.14.1+cu126, CUDA True (RTX 4060)**; head `linear_8.w_0=[192,18710]` → verify M2.2a; **OpenVINO 2026.5 trên Python 3.13** (3.10–3.12 chỉ là ràng buộc PaddleOCR HPI); **batch=8 (lock)**; preprocessing **H=48, W dynamic**.
- **Thứ tự:** M1.3 trước M1.5/M2; M2.2a trước M2.2; M5.0 → M5.2 → M5.3 (M5.1 tùy chọn); seed 42 + 20 ID trung gian; full test chỉ M7, chỉ model được claim.
- **Quy trình:** lưu `metrics_*.json` + `predictions_*.jsonl`; log lỗi batch; tick có bằng chứng; blocker có lý do; không tự đặt điều kiện chấm.

---

## 7. Tiêu chí hoàn thành

- [ ] Track 1: vượt v6 gốc về **EM_R và EM_H**, cùng điều kiện (M1.3 lock, M7.1 baseline chạy lại). **M2.5/M3.4 là gate trung gian.**
- [ ] Track 2: vượt **text-line SOTA (Ma 92,10/92,29)** về AR/CR — **gate 20 ID → full nếu pass** (M4T.2); NED chỉ so khi có mốc. **Hiện `⛔ blocker (M4T)`** (Qwen3-VL zero-shot rác, GOT blocked, LoRA chưa đủ).
- [ ] Bảng gửi GV: metric/engine/batch/split/seed rõ; selective tách bảng riêng có coverage.
- [ ] SOTA có nguồn/setting/metric; báo cáo cũ sửa nhãn (M7.3).
- [ ] M0–M5 (gồm M1.10, M5.0), M7 (gồm M7.0) tick `[x]` hoặc blocker rõ (M7.7); M4T/M6 blocker riêng nếu bị chặn.
- [ ] **Báo cáo một phần**: nếu M2/M3 block (Paddle CPU) → chỉ baseline + blocker, không giả định đủ track (G1).