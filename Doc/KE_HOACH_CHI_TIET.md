# Kế hoạch đồ án SN14: Chinese OCR trên M5HisDoc, giao thức A

Phiên bản **2.0, 2026-12-04**. Bản này viết lại toàn bộ kế hoạch theo `Doc/Guideline.pdf`. Bản v1.5 (viết trước khi có Guideline) xem trong git ở commit `38c8616`.

**Tóm tắt.** Nhóm chọn **giao thức A** (nhận dạng từng dòng, cắt theo nhãn). Hướng cộng điểm chính là **Hướng 1**: fine-tune và cải tiến PP-OCRv6 trên M5HisDoc. Mục tiêu đặt ra là vượt bản gốc trên cả H và R, và nếu được thì vượt luôn mốc Ma et al. (H 90,83 / R 92,10). Pilot 1 epoch đã đạt 91,67 (R) / 91,04 (H) trên val, trong khi bản gốc chỉ đạt 79,83 / 78,16.

> **Quy ước tick:** chỉ đổi `- [ ]` thành `- [x]` khi việc đã xong và có bằng chứng. Ghi cùng dòng: `✅ <ngày> — <đường dẫn file kết quả hoặc lệnh>`. Việc bị chặn thì giữ `[ ]` và thêm dòng `⛔ <lý do>`.

---

## 0. Các quyết định đã chốt

| Ngày | Quyết định | Lý do và bằng chứng |
|---|---|---|
| 2026-12-04 | **Giao thức A** | B mất 11,1 điểm AR ở khâu phát hiện dòng và thêm 20,9 điểm ở khâu thứ tự đọc (mục 3). B không xét tập H. Mốc của B (93,76) đòi cả ba khâu gần hoàn hảo. |
| 2026-12-04 | **Hướng 1 là hướng chính** | Pilot cho thấy cải thiện khoảng +12 điểm trên cả R và H. Chỉ cần đạt một trong hai hướng là được cộng điểm. |
| 2026-12-04 | Huấn luyện bằng GPU trong env riêng tạm thời `nlpck-gpu` | Người dùng cho phép. Huấn luyện trên CPU mất nhiều ngày cho mỗi epoch nên không khả thi. |
| 2026-12-04 | Chọn cấu hình trên val, chạy test **đúng một lần** cho phương pháp của nhóm | Theo Guideline (Quy trình, mục 1). |
| 2026-12-04 | Xóa `outputs/train_smoke` | Thư mục này được tạo từ dữ liệu **test** (2.506 dòng trùng nhãn của 20 trang test), gây rò rỉ test. |

**Câu hỏi nên hỏi giảng viên (không chặn tiến độ).** Guideline định nghĩa Hướng 2 là "dùng mô hình khác". Nếu bản PP-OCRv6 cải tiến của nhóm vượt cả 90,83 (H) và 92,10 (R), kết quả đó có được tính là vượt mốc công bố không? Cho tới khi có trả lời, báo cáo coi đây là Hướng 1 và chỉ ghi thêm phần so sánh với mốc Ma et al.

---

## 1. Yêu cầu của Guideline và cách đáp ứng

| Yêu cầu (Guideline) | Cách làm | Sản phẩm |
|---|---|---|
| Chạy PP-OCRv6 gốc và phương pháp của nhóm trên cùng tập test, cùng giao thức | Cả hai mô hình dùng cùng một `predict.py`, cùng một bộ ảnh dòng test đã cắt sẵn, cùng một `evaluate_ar.py` | `03_predictions/*.jsonl` |
| Giao thức A: cắt ảnh theo vùng dòng trong nhãn, lưu mã trang và mã dòng; hai mô hình nhận **cùng bộ ảnh dòng** | Cắt ảnh test **một lần** bằng `make_line_crops.py`, lưu PNG (nén không mất dữ liệu) kèm file manifest `subset, page_id, line_id, path`. Cả hai mô hình đọc từ manifest này | `outputs/crops/test/` và manifest |
| Báo cáo AR riêng trên H và trên R, theo §4.2 và Bảng 4 của M5HisDoc | AR tính gộp trên toàn bộ ký tự của từng tập: `100 × (1 − ΣED / ΣN)` | `04_results/comparison.csv` |
| Dùng cùng quy tắc chuẩn hóa và cách tổng hợp cho hai mô hình | Chỉ áp dụng một quy tắc: **bỏ khoảng trắng** trong dự đoán (nhãn không có khoảng trắng nào, đã kiểm). Không đổi dạng chữ, không gộp chữ dị thể | `evaluate_ar.py` |
| Dùng split chính thức; chọn cấu hình trên val; dành test cho lần cuối | Train trên `split_train`, chọn cấu hình và checkpoint trên `split_val`, chạy test một lần ở P4 | Nhật ký thí nghiệm (mục 6) |
| Giữ phiên bản R và H của cùng một trang trong cùng phần chia | Dùng chung danh sách id cho R và H (hai bản cùng id) | `01_data/test_ids.txt` |
| Ghi biến thể, checkpoint, phiên bản phần mềm, dữ liệu fine-tune, tiền xử lý và hậu xử lý | README và báo cáo có bảng "Thiết lập" (mục 7) | README.md, report.pdf |
| Lưu dự đoán theo mã mẫu, **kể cả đầu ra rỗng** | Mỗi dòng một bản ghi JSON: `{"subset":"R","page_id":"image_…","line_id":k,"pred":"…"}`. `evaluate_ar.py` báo lỗi nếu thiếu hoặc thừa mẫu nào | `03_predictions/` |
| Báo cáo có phương pháp, thiết lập, bảng theo mẫu trang 3, phân tích lỗi có ví dụ (mã mẫu, nhãn, dự đoán của hai mô hình) | Theo P5 | report.pdf |
| Bảng xin cộng điểm: ghi mô hình, mốc đã vượt, chênh lệch theo điểm phần trăm; gửi kèm mã chấm, cấu hình, file dự đoán | Theo P5 | comparison.csv và gói ZIP |
| Trước khi nộp: chạy lại mã tính AR trên hai file dự đoán và đối chiếu với bảng trong báo cáo | Bước cuối của P5 | — |

---

## 2. Cách đánh giá theo giao thức A (khóa trước khi chạy test)

- **Ảnh dòng dùng chung.** Lấy polygon trong `label_textline` → bao bằng `minAreaRect` → nắn phối cảnh (`warpPerspective`) → xoay 90° ngược chiều kim đồng hồ nếu chiều cao lớn hơn 1,25 lần chiều rộng (dòng dọc). Mã ở `crop.py`. Bước xoay nằm trong khâu cắt dùng chung vì PP-OCRv6 chỉ đọc được dòng ngang.
  - Nếu sau này đổi cách cắt (P2.4) thì phải đo lại **cả hai** mô hình trên val, và chốt lại trước P4.
- **Mã mẫu.** `line_id` là chỉ số của dòng trong file nhãn, đếm từ 0. File test có 51.175 dòng cho mỗi tập. Dòng có nhãn rỗng vẫn được giữ lại và chấm.
- **Công thức AR.** Với mỗi dòng, tính số phép thay (S), xóa (D), chèn (I) bằng khoảng cách Levenshtein ở mức ký tự. Sau đó cộng dồn trên cả tập: `AR = 100 × (1 − Σ(S+D+I) / ΣN)`. Báo kèm CR = `100 × (1 − Σ(S+D) / ΣN)` để đối chiếu với Bảng 4.
- **Kiểm thử của `evaluate_ar.py`:**
  - Ví dụ trong Guideline (N=100, S=3, D=2, I=1) phải ra AR = 94%.
  - Chấm lại file dự đoán zero-shot trên val (300 trang đầu) phải ra đúng R 79,83 / H 78,16. Lưu ý đây là số **chưa** bỏ khoảng trắng; khi bỏ khoảng trắng thì mốc kiểm cũng phải tính lại theo đúng quy tắc đó.
- **Cách chạy suy luận, giống nhau cho cả hai mô hình.** Dùng `paddleocr.TextRecognition` (PaddleX predictor) để PP-OCRv6 tự resize về chiều cao 48, giữ tỉ lệ khung hình, rộng tối đa 3.200. Ảnh được sắp theo tỉ lệ khung hình, rồi chia batch sao cho số ảnh × chiều rộng sau padding không vượt ngân sách. Nếu không giới hạn, batch toàn dòng rất dài sẽ làm crash GPU 8 GB (lỗi 0xC0000409).

---

## 3. Hiện trạng đã kiểm chứng (2026-12-04)

| Mục | Kết quả |
|---|---|
| Dữ liệu | Split 2.000/1.000/1.000 trang, không trùng nhau. Mỗi tập có 101.370 / 49.367 / 51.175 dòng (train/val/test). Có 96% dòng dọc. Từ điển 16.151 ký tự, cộng ký tự `#` (đánh dấu chữ không đọc được) thành 16.152. |
| Độ dài dòng (train) | 7,3% số dòng dài hơn 25 ký tự, chiếm **22,8%** tổng số ký tự. Dòng dài nhất 58 ký tự. Tỉ lệ rộng/cao: trung vị 7,6; 99% dưới 32; lớn nhất 88. |
| Từ điển PP-OCRv6 (18.708 ký tự) | Chỉ chứa 10.232 trong 16.152 ký tự M5HisDoc. Ký tự ngoài từ điển chiếm 7,14% ký tự test và gây ít nhất 36,7% (R) / 32,6% (H) số lỗi của bản gốc. |
| **PP-OCRv6 gốc, toàn bộ test** | **R 80,52 / H 78,11** (CR 80,83 / 78,43), N = 543.751 ký tự mỗi tập. Mất khoảng 9 phút mỗi tập trên GPU. Nếu bỏ khoảng trắng: 80,63 / 78,22. |
| PP-OCRv6 gốc, val (300 trang đầu) | R 79,83 / H 78,16 |
| **Pilot fine-tune 1 epoch** (val 300 trang) | **R 91,67 / H 91,04** (CR 92,04 / 91,39). Huấn luyện 7.860 bước trong 52 phút. |
| Chỉ chép trọng số đầu ra, chưa huấn luyện (val 300 trang) | 73,53 / 71,83. Bước này chỉ có giá trị làm điểm khởi đầu. Chưa so với khởi tạo ngẫu nhiên. |
| Thử giao thức B (100 trang R test, cùng bộ nhận dạng) | Dùng dòng của nhãn: 80,36 → dùng detector PP-OCRv6: 69,26 → thêm quy tắc xếp cột phải sang trái: 48,40 |
| Phần cứng | RTX 4060 Laptop 8 GB, RAM 15,7 GB. GPU bị hạ xung do nhiệt khi chạy lâu (73°C, 2.010/3.105 MHz). |

Lưu ý: bảng 4 của M5HisDoc dùng ảnh cao 96, rộng tối đa 1.536, có TPS, huấn luyện 50 epoch. Cách cắt ảnh dòng của các tác giả có thể khác của nhóm, nên phép so với mốc Ma et al. chỉ mang tính tham khảo. Phép so có giá trị chứng minh là so với PP-OCRv6 gốc do nhóm tự chạy.

---

## 4. Phương pháp đề xuất: PP-OCRv6-M5 (dùng cho Hướng 1)

Giữ nguyên kiến trúc **PP-OCRv6_medium_rec**: backbone PPLCNetV4, neck lightsvtr, head CTC; nhánh NRTR chỉ dùng lúc huấn luyện. Bản gốc là mô hình chính thức `PP-OCRv6_medium_rec`, biến thể lớn nhất trong ba bản tiny/small/medium, và cũng là mặc định của pipeline. Các thay đổi so với bản gốc:

1. **Từ điển M5HisDoc** gồm 16.152 ký tự (`char_dict` cộng `#`). Head CTC có kích thước 16.154 (thêm ký tự blank ở đầu và khoảng trắng ở cuối). Head NRTR có kích thước 16.158.
2. **Chép trọng số đầu ra:** 10.232 ký tự có sẵn trong từ điển gốc được giữ nguyên trọng số đã huấn luyện. 5.920 ký tự mới được khởi tạo ngẫu nhiên theo độ lệch chuẩn của các hàng cũ.
3. **Fine-tune** trên ảnh dòng train của cả R và H, tổng 202.736 dòng.
4. **Hỗ trợ dòng dài.** Nâng `max_text_length` từ 25 lên 60; công thức gốc bỏ hẳn 22,8% số ký tự huấn luyện. Ảnh giữ tỉ lệ khung hình (`ds_width`), rộng tối đa 2.048, thay vì bị ép về chiều rộng 320.
5. **Chia batch theo ngân sách pixel** (`BudgetSampler`): xếp ảnh theo tỉ lệ khung hình, chọn chiều cao 32/48/64, giới hạn số ảnh × cao × rộng ≤ 460.800 pixel. Nhờ đó dòng dài vừa với 8 GB.
6. **Kỹ thuật huấn luyện** (không ảnh hưởng độ chính xác, ghi lại để người khác chạy lại được):
   - mixed precision AMP O1;
   - đặt `FLAGS_gpu_memory_limit_mb=7200` để bộ nhớ không tràn sang RAM;
   - `FastWarpMLS`: bản vector hóa của phép làm méo ảnh TIA, nhanh hơn 10 lần, vì trên Windows Paddle chỉ nạp dữ liệu bằng một tiến trình.

Đóng góp của từng thay đổi (1/2/4) được tách ra bằng các thí nghiệm ở mục 6.

---

## 5. Các mốc công việc

### P1: Dọn mã và dựng pipeline cuối (khoảng 0,5 ngày)

- [ ] P1.1 Clone PaddleOCR vào `third_party/PaddleOCR` (thêm vào gitignore), ghim commit `5cf92330`. Chuyển mã pilot từ thư mục tạm vào `02_code/`:
  - `budget_sampler.py`, `fast_warp_mls.py`, `train.py` (script khởi chạy), `remap_head.py`, `add_wh.py`, `prep_rec_crops.py`;
  - file cấu hình pilot.
- [ ] P1.2 Gom `dataset.py`, `crop.py`, phần metric của `src/ocr_bench` vào `02_code/m5ocr/`.
  - Xóa mã lỗi thời hoặc nguy hiểm: `src/ocr_train/prepare_rec_dataset.py` (mặc định lấy split **test**), `configs/rec_v6_medium_extended.yml` (trỏ tới `train_smoke` đã xóa), `env_check.py` (chỉ chấp nhận Paddle chạy CPU), `scripts/eval_rec.py` (mẫu 20 trang, khóa batch=8), `src/ocr_models` (RapidOCR), `src/ocr_post`, `requirements_openvino.txt`.
  - Đổi `sample_ids()` để bắt buộc truyền `split`.
- [ ] P1.3 Viết `make_line_crops.py`:
  - train/val: JPEG q95 cộng file nhãn `path\ttext\tw\th`;
  - test: PNG cộng manifest;
  - script báo lỗi nếu split test bị dùng cho dữ liệu huấn luyện.
  - Ghi `01_data/test_ids.txt` (2.000 dòng dạng `R\timage_…` / `H\timage_…`).
- [ ] P1.4 Viết `predict.py` (`--model official|<thư mục export>`, `--manifest`, `--out`) và `evaluate_ar.py` (kiểm đủ mẫu; xuất AR/CR/S/D/I theo từng tập; tùy chọn `--csv`). Viết test theo mục 2.
- [ ] P1.5 Kiểm tra tái lập trên val, **không đụng test**:
  - `predict.py` chạy bản gốc trên 300 trang val đầu phải ra đúng 79,83 / 78,16;
  - chạy lại lần hai phải ra dự đoán giống hệt từng dòng.
- [ ] P1.6 Viết `requirements-gpu.txt` (đóng băng env `nlpck-gpu`) và README phần cài đặt: Python 3.12.16, paddlepaddle-gpu 3.3.1 (cu126), paddleocr 3.7.0, paddlex 3.7.2, PaddleOCR repo `5cf92330`.

### P2: Thí nghiệm tách đóng góp trên val (khoảng 4 giờ GPU; mỗi thí nghiệm 1 epoch, đo trên 300 trang val đầu)

- [x] P2.0 Pilot (gồm thay đổi 1–6) đạt R 91,67 / H 91,04. ✅ 2026-12-04 — `outputs/checkpoints/pilot2/`, đã export ra `outputs/checkpoints/export/pilot2_ep1`.
- [ ] P2.1 Giống P2.0 nhưng khởi tạo head ngẫu nhiên, để đo tác dụng của việc chép trọng số (thay đổi 2).
- [ ] P2.2 Giống P2.0 nhưng dùng cách đưa ảnh vào như bản gốc (`max_text_length` 25, chiều rộng cố định 320, sampler gốc, có AMP), để đo tác dụng của hỗ trợ dòng dài (thay đổi 4–5).
- [ ] P2.3 (tùy chọn) Chiều cao ảnh 64 thay vì 48, hoặc tắt TIA. Chỉ làm nếu P3 còn dư thời gian.
- [ ] P2.4 (tùy chọn) Cách cắt khác cho tập H, ví dụ nắn polygon nhiều điểm thay vì `minAreaRect`. Nếu đổi thì đo lại **cả bản gốc** trên val và chốt trước P4.

### P3: Huấn luyện chính (khoảng 7–9 giờ, chạy qua đêm)

- [ ] P3.1 Dùng cấu hình tốt nhất từ P2, huấn luyện **8 epoch**, learning rate cosine, lưu checkpoint mỗi epoch. Trước khi chạy: cắm sạc, tắt bớt ứng dụng (Edge, SQL Server) để có RAM.
- [ ] P3.2 Đo checkpoint các epoch 2, 4, 6, 8 trên 300 trang val đầu. Đo hai checkpoint tốt nhất trên **toàn bộ val** (1.000 trang).
- [ ] P3.3 **Quy tắc chọn checkpoint, cố định từ trước:** lấy checkpoint có trung bình `(AR_R + AR_H)/2` cao nhất trên toàn bộ val; nếu bằng nhau thì lấy epoch muộn hơn. Export checkpoint đó, ghi sha256.
- [ ] P3.4 Nếu đường AR trên val vẫn còn tăng ở epoch 8 thì chạy tiếp từ checkpoint, tối đa 4 epoch nữa, ghi lý do vào nhật ký.

### P4: Đánh giá test một lần (khoảng 30 phút)

- [ ] P4.1 Chạy `predict.py` cho PP-OCRv6 gốc và cho PP-OCRv6-M5 trên manifest test, ra `03_predictions/ppocrv6_baseline.jsonl` và `03_predictions/proposed_method.jsonl` (mỗi file 102.350 dòng).
- [ ] P4.2 Chạy `evaluate_ar.py` cho hai file để có AR_H và AR_R, chênh lệch theo điểm phần trăm, và (tùy chọn) khoảng tin cậy 95% bằng bootstrap theo trang.
  - Điền `04_results/comparison.csv` với các cột `method, source, AR_H, AR_R, CR_H, CR_R, lines_H, lines_R, checkpoint`; có dòng Ma et al. ghi nguồn "M5HisDoc, Bảng 4".
- [ ] P4.3 Ghi kết quả đúng như đo được. Không chạy lại test sau khi đã sửa mô hình.

### P5: Báo cáo và đóng gói nộp (khoảng 1 ngày)

- [ ] P5.1 Phân tích lỗi trên test, có mã mẫu, nhãn và dự đoán của hai mô hình:
  - chữ gần hình hoặc dị thể;
  - ký tự ngoài từ điển gốc (OOV);
  - dòng dài;
  - `#` (chữ không đọc được);
  - biến dạng hình học ở tập H.
  - Kèm AR theo nhóm độ dài dòng và trên các dòng không có ký tự OOV.
- [ ] P5.2 `report.pdf`: bài toán và phương pháp (giao thức A, lý do chọn, các thay đổi ở mục 4 kèm kết quả P2), thiết lập (mục 2 và 7), bảng theo mẫu trang 3, phân tích lỗi, kết luận. Nếu xin cộng điểm thì ghi rõ mốc và chênh lệch.
- [ ] P5.3 `README.md`: tên nhóm và thành viên, giao thức A, phiên bản thư viện, checkpoint, cách đặt đường dẫn tới M5HisDoc, lệnh dự đoán, lệnh tính lại AR.
- [ ] P5.4 Đóng gói `SN14_<MSSV…>.zip` theo cấu trúc ở mục 10. Chạy lại `evaluate_ar.py` trên hai file trong gói, đối chiếu từng con số với báo cáo.

### P6 (tùy chọn, chỉ khi P5 xong sớm): ứng viên cho Hướng 2

- [ ] Fine-tune một mô hình khác PP-OCRv6 (ví dụ `PP-OCRv5_server_rec`, chưa kiểm chứng) bằng cùng pipeline. Chọn trên val, test một lần. Để vượt mốc phải đạt H > 90,83 **và** R > 92,10.

---

## 6. Nhật ký thí nghiệm trên val

| ID | Cấu hình | Epoch | Val 300 trang R / H | Ghi chú |
|---|---|---:|---|---|
| E0 | PP-OCRv6 gốc | — | 79,83 / 78,16 | mốc tham chiếu |
| E0b | Chép trọng số đầu ra, chưa huấn luyện | 0 | 73,53 / 71,83 | chỉ dùng làm điểm khởi đầu |
| P2.0 | Thay đổi 1–6 | 1 | **91,67 / 91,04** | 52 phút |
| P2.1 | P2.0, head ngẫu nhiên | 1 | | |
| P2.2 | P2.0, cách đưa ảnh vào như bản gốc | 1 | | |
| P3 | cấu hình chọn được | 8 | | chọn theo P3.3 |

---

## 7. Môi trường và khả năng chạy lại

- **Huấn luyện và suy luận:** env conda `nlpck-gpu` tại `D:/anaconda3/envs/nlpck-gpu`, gọi thẳng `python.exe` (lệnh `conda run` bị lỗi plugin). Python 3.12.16, paddlepaddle-gpu 3.3.1 (CUDA 12.6), cuDNN 9.5 theo pip; Paddle cảnh báo cuDNN 9.9 nhưng chạy bình thường. paddleocr 3.7.0, paddlex 3.7.2, repo PaddleOCR `5cf92330`.
- **Checkpoint gốc:**
  - để suy luận: model chính thức `PP-OCRv6_medium_rec` (PaddleX tự tải về `~/.paddlex/official_models/`);
  - để fine-tune: `PP-OCRv6_medium_rec_pretrained.pdparams`, sha256 bắt đầu `c4a11042`, kết thúc `a7e92`.
- **Lệnh huấn luyện:** `FLAGS_gpu_memory_limit_mb=7200 python 02_code/train.py third_party/PaddleOCR -c 02_code/configs/ppocrv6_m5.yml`.
- **Cấu hình pilot:**
  - Adam, learning rate 3e-4 giảm theo cosine, L2 3e-5;
  - AMP O1, `max_text_length` 60;
  - `BudgetSampler` (ngân sách 460.800 pixel, tối đa 96 ảnh/batch, rộng tối đa 2.048, chiều cao 32/48/64);
  - tăng cường RecAug có TIA (dùng FastWarpMLS), không dùng RecConAug.
- **Dữ liệu sinh ra:** nằm trong `outputs/` (không đưa lên git): `rec_data/v0` (ảnh dòng train/val, 6,6 GB), `checkpoints/`, `crops/test/`.
- Env base (Python 3.13, Paddle chạy CPU) không còn dùng cho đồ án. Sau khi nộp có thể xóa env `nlpck-gpu`.

---

## 8. Rủi ro và cách xử lý

| Rủi ro | Xử lý |
|---|---|
| Kết quả trên test thấp hơn val (độ lệch từng thấy giữa val và test khoảng ±0,7 điểm) | Hướng 1 có biên rất rộng (khoảng 12 điểm). Với mốc Ma et al., không hứa trước; báo cáo trung thực. |
| GPU hạ xung do nhiệt, RAM bị phân trang khi chạy lâu | Chạy qua đêm, cắm sạc, tắt bớt ứng dụng. Lưu checkpoint mỗi epoch để chạy tiếp được nếu bị ngắt. |
| Bộ nhớ GPU tràn sang RAM | Giữ `FLAGS_gpu_memory_limit_mb=7200`. Theo dõi `max_mem_reserved` trong log. |
| AMP gặp tràn số | Tỉ lệ bỏ bước rất thấp (4 trên 7.860 bước). Nếu loss thành NaN liên tục thì chuyển sang fp32 với ngân sách pixel nhỏ hơn. |
| Thư mục tạm của phiên làm việc bị xóa | Làm P1.1 trước mọi việc khác. |
| Lỡ đánh giá trên test nhiều lần | Chỉ `predict.py` được đọc manifest test. P4 chạy đúng một lần và được ghi vào nhật ký. |

---

## 9. Thay đổi so với v1.5

Những phần của v1.5 bị bỏ vì không khớp Guideline hoặc không còn cần:
- dùng EM làm metric quyết định (Guideline dùng AR);
- mẫu 20 trang làm cổng kiểm tra và khóa batch = 8;
- Track 2 bằng VLM;
- distill sang bản small;
- selective prediction, tức bỏ qua dòng không chắc (Guideline yêu cầu có dự đoán cho mọi mẫu);
- OpenVINO;
- chỉ cho phép Paddle chạy CPU (lựa chọn A2+A3: chỉ train head trên một phần dữ liệu).

Bảng SOTA cũ được thay bằng các mốc do Guideline chỉ định.

---

## 10. Cấu trúc nộp bài (theo Guideline, trang 4)

```text
SN14_<MSSV1>_<MSSV2>/
├── README.md
├── report.pdf
├── 01_data/test_ids.txt            # 2.000 dòng: R|H <tab> page_id
├── 02_code/
│   ├── configs/                    # ppocrv6_m5.yml, dict_m5.txt
│   ├── m5ocr/                      # dataset, crop, budget_sampler, fast_warp_mls
│   ├── make_line_crops.py  remap_head.py  train.py
│   ├── predict.py
│   └── evaluate_ar.py
├── 03_predictions/
│   ├── ppocrv6_baseline.jsonl      # {"subset","page_id","line_id","pred"} × 102.350
│   └── proposed_method.jsonl
└── 04_results/comparison.csv
```

Trong repo, `01_data/`, `02_code/`, `03_predictions/`, `04_results/` nằm ở thư mục gốc, đúng như cấu trúc nộp, để khi nộp chỉ cần nén lại.
