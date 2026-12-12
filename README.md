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
- `Bao_cao_IMRaD_BERT.docx`: Báo cáo khoa học theo cấu trúc IMRaD.
- `BERT cho phân loại cảm xúc Anh–Việt.pptx`: Bộ slide thuyết trình.

## Hướng dẫn chạy notebook

1. Mở `demo-bert-architecture .ipynb` bằng Google Colab, Kaggle hoặc Jupyter.
2. Chọn GPU nếu có.
3. Tại cell **RUN SETTINGS**, đặt `MODE = "QUICK"` để kiểm tra nhanh pipeline hoặc `MODE = "FULL"` để thu thập kết quả dùng trong báo cáo.
4. Chạy `Run All`.

Notebook lưu kết quả và checkpoint riêng trong thư mục `bert_research_outputs/QUICK` hoặc `bert_research_outputs/FULL`. Các số liệu ở chế độ `QUICK` không dùng để báo cáo.
