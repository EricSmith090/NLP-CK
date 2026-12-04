# Kế hoạch v2 — vượt SOTA M5HisDoc (nhận dạng dòng) và vượt PP-OCRv6 gốc

Phiên bản: **2.0 — 2026-12-04**. Thay cho lịch chính của `KE_HOACH_CHI_TIET.md` (v1.5). File v1.5 giữ nguyên để tra cứu: code M1 trong đó vẫn dùng, nhưng **mọi con số trong v1.5 coi như chưa kiểm chứng** cho tới khi chạy lại trên máy train.

**Deadline:** **23:59:59 ngày 31/12/2026** · **Máy train:** Laptop (RTX5060 - 8GB VRAM - 32GB RAM)

> Quy ước giữ từ v1.5: mốc nào xong thì đổi `- [ ]` → `- [x]` kèm `✅ <ngày giờ> — bằng chứng: <file/lệnh>`. Bị chặn thì giữ `[ ]` và thêm `⛔ <lý do>`.

---

## 1. Đề bài đã chốt

**Lời thầy (2026-12-03):** được tự chọn model, nhưng bắt buộc so với PP-OCRv6 trong cùng điều kiện đánh giá. Có 2 cách lấy điểm cộng:
- **Track 1:** cải tiến PP-OCRv6 và tốt hơn bản gốc.
- **Track 2:** dùng model khác và vượt SOTA đã công bố trên M5HisDoc.

Đạt được thì gửi thầy bảng so sánh.

**Giao thức (thầy trả lời 2026-12-04 09:05):** chọn 1 trong 2.
1. **Nhận dạng từng dòng cắt theo nhãn.** Báo cáo AR riêng trên H và R, phải vượt **cả hai**: **90,83 % (H)** và **92,10 % (R)** (Bảng 4 của bài M5HisDoc).
2. OCR toàn trang, chỉ trên tập test R, theo giao thức của TongGuOCR, mốc AR 93,76 %.

**Nhóm chọn giao thức 1.** Lý do:
- Không phải tự phát hiện dòng, nên không mất điểm vì detector sai.
- Đúng loại bài toán của phần nhận dạng PP-OCRv6.
- Mốc giao thức 2 do một model 1 tỷ tham số đạt được, model đó còn train thêm 3,16 triệu trang ngoài.

**Chỉ số:** `AR = (N − S − D − I) / N`, cộng gộp trên toàn bộ tập test (đã cài trong `src/ocr_bench/metrics.py`). CR và EM chỉ là số phụ.

**Bỏ khỏi lịch chính** vì không giúp đạt hai mục tiêu trên:
- Distill: Khanh đã xác nhận đó là phương án cho máy yếu.
- Phát hiện dòng / end-to-end.
- Selective prediction: bỏ các dòng model không chắc để tăng điểm, cách này không hợp lệ khi so SOTA.
- OpenVINO.
- Thử VLM / LoRA (Qwen3-VL, Florence, GOT).

## 2. Luật đánh giá (áp dụng cho mọi model)

- **Cùng cách cắt dòng** cho mọi model: `crop.py` (minAreaRect → warpPerspective → xoay 90° ngược chiều kim đồng hồ khi dòng dọc). Nếu cải tiến cách cắt (M4b) thì báo cả số của PP-OCRv6 với cách cắt mới.
- **Chỉnh và chọn model trên `split_val`. `split_test` chỉ chạy ở M6**, mỗi model được báo cáo chạy đúng 1 lần.
- **Test đủ 1.000 ảnh mỗi tập (51.175 dòng mỗi tập).** Mẫu 20 ảnh chỉ để chạy thử (sai số ±2–3 điểm), không dùng để kết luận.
- Batch: ghi rõ batch trong mọi file kết quả. v1.5 ghi nhận một số engine cho kết quả lệch theo batch, nên báo cáo cuối dùng cùng một batch cho mọi model.
- Lưu `metrics_*.json` + `predictions_*.jsonl` cho mọi lần chạy. Số đưa vào báo cáo phải đọc từ các file này.

## 3. Mốc so sánh

| Dòng trong bảng gửi thầy | R (AR %) | H (AR %) |
|---|---:|---:|
| SOTA nhận dạng dòng (Ma et al., ICFHR 2020) | 92,10 | 90,83 |
| CRNN (bài M5HisDoc) | 91,36 | 90,09 |
| PP-OCRv6_medium_rec zero-shot (từ điển gốc 18.708) | _M1.5_ | _M1.5_ |
| PP-OCRv6_medium_rec fine-tune thường (từ điển 16.152) | _M3_ | _M3_ |
| **Bản cải tiến của nhóm** | _M4/M6_ | _M4/M6_ |

Số tham khảo, chưa kiểm chứng (v1.5, mẫu 20 ảnh): zero-shot AR 85,51 (R) / 84,37 (H).

## 4. Milestones

Chỉ ghi chi tiết cho mốc kế tiếp. Các mốc sau sẽ được chia nhỏ khi tới lượt.

**Lịch (hạn chót mỗi mốc):** khoảng 5–9 ngày làm việc trong gần 4 tuần, nên còn dư thời gian. Phần dư dồn vào cải tiến (M4) và dự phòng ở cuối, không kéo dài các mốc đầu.

| Mốc | Hạn | Ghi chú |
|---|---|---|
| M1 Máy train chạy được + zero-shot đủ test | **06/12** | Nếu M1.3 bị chặn (Paddle GPU) → chuyển R1 ngay, không chờ |
| M2 Dữ liệu train | **07/12** | Làm song song với M1.4–M1.5 được |
| M3 Fine-tune thường | **10/12** | Train qua đêm |
| M4 Cải tiến | **21/12** | Mỗi vòng thử ≈ 1 đêm train |
| M5 TongGuOCR (tùy chọn) | **21/12** | Song song, máy Khanh |
| M6 Test cuối + bảng + báo cáo | **26/12** | Gửi thầy bảng so sánh |
| Dự phòng | 27–31/12 | Sửa báo cáo, nộp trước 23:59:59 ngày 31/12 |

### M1 — Máy Khoa chạy được + mốc zero-shot đủ test  `[½–1 ngày]`

- [x] M1.1 Đặt dữ liệu vào `NLP-CK/data/M5HisDoc` (`data/` đã gitignore). ✅ 2026-12-04 — bằng chứng: Khoa chuyển cả folder vào (thay cho junction); kiểm tra: 4 file gốc (`char_dict.txt`, `split_{train,val,test}.txt`), mỗi tập `regular`/`hard` có 4.000 ảnh + 4.000 `label_textline` + 4.000 `label_char` = 24.004 file, đúng số của bản gốc; chỗ cũ `Group Project/M5HisDoc` đã trống.
- [x] M1.2 ✅ 2026-12-04 — bằng chứng: `env_check.py` viết lại: chỉ dừng khi thiếu Python ≥ 3.10 / cv2 / paddle / paddleocr; card GPU và bản CUDA chỉ in ra; `check(require_gpu=True)` dành cho script train; giữ thứ tự import torch trước paddle. Các script hiện có gọi `check()` không đổi. Yêu cầu ban đầu: sửa `env_check.py`: bỏ phần gắn cứng "4060" / `cu126` / Paddle CPU-only. Chỉ kiểm tra những gì code thật sự cần (Python, cv2, Paddle import được, có GPU hay không), và in ra cấu hình thay vì dừng chương trình.
- [ ] M1.3 Kiểm tra `paddlepaddle-gpu` có bản hỗ trợ RTX 50 (Blackwell, sm_120) chưa. Có thì tạo **venv riêng** cho train. Không có thì `⛔` và chuyển sang phương án torch (xem mục 5, rủi ro R1).
- [ ] M1.4 Cài bộ train PaddleOCR (repo hoặc plugin PaddleX) vào venv đó. Train thử vài step trên `outputs/train_smoke` để chắc lệnh train chạy được trên GPU.
- [ ] M1.5 Mốc zero-shot **đủ test** (R + H) bằng `scripts/eval_rec.py`, chạy GPU, lưu `metrics_full_zeroshot.json` → điền vào bảng mục 3.

Xong M1 khi: lệnh train chạy được trên GPU và có số zero-shot trên đủ tập test.

### M2 — Dữ liệu train  `[½ ngày]`

Cắt toàn bộ dòng của `split_train` + `split_val` (R và H) ra ảnh kèm file nhãn theo định dạng PaddleOCR. Thống kê độ dài nhãn và tỉ lệ rộng/cao để chọn kích thước ảnh đầu vào và giới hạn độ dài.
Đã biết: dòng dài nhất 149 chữ, dòng trên 25 chữ chiếm 17 % số chữ, tỉ lệ rộng/cao ở p99 ≈ 29.

### M3 — Fine-tune PP-OCRv6_medium_rec kiểu thường  `[1–2 ngày, gồm chạy thử]`

- Từ điển `configs/dict_extended.txt` (16.152 chữ, lớp đầu ra 16.154). **Train toàn bộ model**, không đóng băng backbone.
- **Đặt giới hạn độ dài nhãn ≥ 150 và tăng chiều rộng ảnh khi train.** Mặc định của PaddleOCR (giới hạn 25 chữ, rộng 320 px) có nguy cơ loại hoặc ép dẹt dòng dài. Cần kiểm tra trong code thật xem dòng vượt giới hạn có bị bỏ không.
- Giữ cả nhánh CTC và NRTR (theo bài PP-OCRv6, NRTR giúp thêm 1,2–1,5 điểm).
- Chạy thử 1–2 epoch để đo tốc độ, rồi mới chọn số epoch.

Kết quả M3 là dòng "fine-tune thường" trong bảng. Nếu đã vượt 90,83 / 92,10 trên val thì vẫn làm M4 để có biên an toàn.

### M4 — Cải tiến  `[2–4 ngày]`

Thử lần lượt, mỗi thay đổi đo trên val và giữ lại cái có lợi:
- (a) Kích thước ảnh vào: cao 48 → 64/96, rộng lớn hơn.
- (b) Nắn dòng cong ở tập H bằng các điểm polygon của nhãn (bài M5HisDoc dùng TPS), thay vì chỉ cắt hình chữ nhật nhỏ nhất.
- (c) Dữ liệu tạo thêm cho chữ hiếm: render bằng font có đủ vùng CJK Ext B trở đi. Có 1.831 loại chữ chỉ xuất hiện trong test, và 4.462 loại chỉ xuất hiện 1 lần.
- (d) Model cuối train trên train + val, giữ đúng cấu hình đã chọn.

Đây là **Track 1** (so với PP-OCRv6 gốc). Nếu vượt cả 90,83 và 92,10 thì cũng đạt luôn mục tiêu SOTA.

### M5 — (Song song, tùy chọn) Thử nhanh Track 2  `[½–1 ngày]`

Chạy TongGuOCR (`jzzh2004/TongGuOCR`, 1B, cần transformers ≥ 5) trên các dòng đã cắt của tập val. Nếu thấy hứa hẹn thì chạy test ở M6. Phải ghi rõ: model này dùng thêm dữ liệu ngoài, và chạy bằng engine khác. Có thể giao cho Khanh, vì inference vừa đủ GPU 8 GB.

### M6 — Test cuối, bảng gửi thầy, báo cáo  `[1 ngày]`

Chạy test đủ cho: zero-shot, fine-tune thường, bản cải tiến (và TongGuOCR nếu có). Điền bảng mục 3, viết README (cách chạy lại) và báo cáo.

**Tổng: khoảng 5–9 ngày làm việc.** Thời gian train thật sẽ đo ở bước chạy thử của M3.

## 5. Rủi ro

| # | Rủi ro | Cách xử lý |
|---|---|---|
| R1 | Paddle GPU chưa hỗ trợ RTX 50 | Thử bản CUDA mới nhất. Không được thì train model dòng CTC bằng PyTorch (ví dụ OpenOCR SVTRv2), khi đó tính là Track 2. |
| R2 | Train lâu hơn dự kiến | Chạy thử trước, train qua đêm, bắt đầu bằng ảnh nhỏ. |
| R3 | Tập H không vượt 90,83 | Ưu tiên M4b (nắn dòng) và M4a. Báo cáo trung thực nếu chỉ đạt Track 1. |
| R4 | Ký tự `#` (chữ không đọc được) chưa rõ cách xử lý khi chấm | Đọc code chấm điểm chính thức của M5HisDoc trước M6. Tạm thời giữ `#` như một chữ bình thường. |

## 6. Chia việc (đề xuất, chờ chốt)

- **Khoa:** M1–M4 (train trên GPU).
- **Khanh:** M2 (cắt dữ liệu, có thể làm trên máy Khanh), M4c (font và dữ liệu tạo thêm), M5 (TongGuOCR).
- **Cả hai:** M6.
