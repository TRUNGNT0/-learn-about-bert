# CÁC HỆ THỐNG THÔNG MINH

- **Tên học phần:** Các Hệ Thống Thông Minh
- **Lớp học phần:** 22Nh15A
- **Tên đề tài (bài báo):** Tìm hiểu và ứng dụng BERT cho phân loại cảm xúc văn bản tiếng Anh và tiếng Việt: so sánh có kiểm soát với TF-IDF và frozen BERT

## Thành viên nhóm

| Thành viên | GitHub ID | Vai trò trong dự án |
|---|---|---|
| Nguyễn Thành Trung | TRUNGNT0 | Thực hiện và trình bày dự án |
| Phan Thanh Sum | PhanThanhSum | Thực hiện và trình bày dự án |


## Mô tả dự án

Dự án nghiên cứu và thực nghiệm mô hình **BERT (Bidirectional Encoder Representations from Transformers)** cho bài toán phân loại cảm xúc văn bản trên hai ngôn ngữ:

- **Tiếng Anh:** SST-2, gồm hai nhãn `negative` và `positive`.
- **Tiếng Việt:** UIT-VSFC, gồm ba nhãn `negative`, `neutral` và `positive`.

Mục tiêu là tìm hiểu cơ chế biểu diễn ngữ cảnh hai chiều, Masked Language Model (MLM) và next sentence prediction (NSP) của BERT, đồng thời đo định lượng lợi ích của fine-tuning BERT so với hai hệ thống đối chứng:

- TF-IDF kết hợp Logistic Regression.
- Frozen BERT kết hợp Logistic Regression.

Nghiên cứu sử dụng giao thức thử nghiệm thống nhất, đánh giá bằng Accuracy và macro-F1 trên nhiều seed. Các thí nghiệm bổ sung gồm learning curve theo lượng nhãn, latency, Expected Calibration Error (ECE), McNemar test, bootstrap paired, stress test và phân tích lỗi.

## Nội dung repository

- `demo-bert-architecture .ipynb`: Notebook thực nghiệm chính, gồm setup, tiền xử lý dữ liệu, huấn luyện, đánh giá, biểu đồ và playground dự đoán cảm xúc.
- `demoweb/`: Ứng dụng web Flask demo phân loại cảm xúc Anh–Việt sử dụng các mô hình đã huấn luyện.
- `Bao_cao_IMRaD_BERT.docx`: Báo cáo khoa học theo cấu trúc IMRaD.
- `BERT cho phân loại cảm xúc Anh–Việt.pptx`: Bộ slide thuyết trình.

## Hướng dẫn chạy notebook

1. Mở `demo-bert-architecture .ipynb` bằng Google Colab, Kaggle hoặc Jupyter.
2. Chọn GPU nếu có.
3. Tại cell **RUN SETTINGS**, đặt `MODE = "QUICK"` để kiểm tra nhanh pipeline hoặc `MODE = "FULL"` để thu thập kết quả dùng trong báo cáo.
4. Chạy `Run All`.

Notebook lưu kết quả và checkpoint riêng trong thư mục `bert_research_outputs/QUICK` hoặc `bert_research_outputs/FULL`. Các số liệu ở chế độ `QUICK` không dùng để báo cáo.

## Hướng dẫn chạy web demo (Flask)

### 1. Tải kết quả và weights từ Kaggle

Truy cập notebook đã chạy sẵn trên Kaggle tại [bert_run](https://www.kaggle.com/code/trungnguyen0510/bert-run/notebook), mở mục **Output** (hoặc **Output → Data**) và tải 2 tệp sau về thư mục gốc của repository:

- `bert_results_FULL.zip`
- `bert_weights_FULL.zip`

### 2. Giải nén đúng cấu trúc thư mục

Hai tệp zip đều có thư mục gốc bên trong là `bert_research_outputs/`, vì vậy cần giải nén vào **2 thư mục riêng biệt** (`bert_results_FULL` và `bert_weights_FULL`) để không bị gộp lẫn vào nhau:

```bash
python3 -m zipfile -e bert_results_FULL.zip bert_results_FULL
python3 -m zipfile -e bert_weights_FULL.zip bert_weights_FULL
```

Sau khi giải nén, cấu trúc sẽ có dạng:
- `bert_results_FULL/bert_research_outputs/FULL/` (chứa `results_summary.csv`, `runs/`, `tokenizers/`, ...)
- `bert_weights_FULL/bert_research_outputs/FULL/checkpoints/` (chứa các file `.pt` và `.joblib`)

### 3. Tạo môi trường ảo và cài đặt thư viện

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r demoweb/requirements.txt
```

*(Nếu dùng `uv`: `uv venv .venv --python 3.13 && uv pip install --python .venv/bin/python -r demoweb/requirements.txt --index-strategy unsafe-best-match`)*

### 4. Khởi chạy web demo

```bash
source .venv/bin/activate
python demoweb/app.py
```

Mở trình duyệt tại `http://127.0.0.1:5000`.

**Lưu ý:**
- Các mô hình **TF-IDF + LR**, **Fine-tuned BERT (B0)** và **Improved BERT (B2)** chạy hoàn toàn offline từ checkpoint đã tải.
- Mô hình **Frozen BERT + LR** sẽ tự tải BERT pre-trained gốc từ HuggingFace trong lần chạy đầu tiên (cần kết nối Internet).
- Nếu cổng `5000` đang bị chiếm, có thể đổi cổng bằng: `PORT=5001 python demoweb/app.py`.
- Xem thêm các biến môi trường và endpoint API tại [demoweb/README.md](demoweb/README.md).
