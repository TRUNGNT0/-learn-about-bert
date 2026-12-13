# Flask demo — BERT phân loại cảm xúc Anh/Việt

Web demo nạp các mô hình đã huấn luyện trong `demo-bert-architecture .ipynb` (MODE=FULL, seed 42):

| Mô hình | File checkpoint | Cần Internet? |
|---|---|---|
| TF-IDF + LR | `<ds>_tfidf_lr.joblib` | Không |
| Frozen BERT + LR | `<ds>_frozen_head.joblib` + BERT gốc từ HuggingFace | Có (lần đầu, tải ~0.4–0.7 GB) |
| Fine-tuned B0 | `<ds>_b0_baseline_s42.pt` | Không |
| Improved B2 (LLRD) | `<ds>_b2_llrd_s42.pt` | Không |

`<ds>` = `sst2` (English) hoặc `vsfc` (Tiếng Việt).

## Chạy

```bash
cd /home/sum/project/-learn-about-bert
source .venv/bin/activate          # venv đã tạo sẵn (Python 3.13)
python demoweb/app.py              # mở http://127.0.0.1:5000
```

Cài lại thư viện (nếu cần): `uv pip install -r demoweb/requirements.txt --index-strategy unsafe-best-match`
(hoặc `pip install -r demoweb/requirements.txt`).

Biến môi trường tuỳ chọn: `PORT` (mặc định 5000), `HOST`, `PRELOAD=0` (không nạp sẵn mô hình khi khởi động),
`BERT_RESULTS_DIR`, `BERT_CKPT_DIR` (đổi đường dẫn thư mục results / checkpoints).

## API

- `POST /api/predict` — `{"lang": "en|vi", "model": "tfidf|frozen|finetuned|improved", "text": "...", "normalize": true}`
- `POST /api/compare` — như trên, chạy mọi mô hình có checkpoint.
- `GET /api/health` — trạng thái checkpoint và các mô hình đã nạp.

`normalize` (chỉ cho tiếng Việt) đưa câu về đúng định dạng UIT-VSFC: viết thường, tách dấu câu bằng khoảng trắng.
