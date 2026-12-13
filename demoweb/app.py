"""Flask demo: phân loại cảm xúc Anh (SST-2) / Việt (UIT-VSFC) với các mô hình đã huấn luyện
trong notebook `demo-bert-architecture .ipynb` (MODE=FULL, seed 42).

Chạy:
    source .venv/bin/activate
    python demoweb/app.py            # http://127.0.0.1:5000

Các mô hình (giống lớp SentimentModels trong notebook):
    tfidf     -> checkpoints/<ds>_tfidf_lr.joblib
    frozen    -> checkpoints/<ds>_frozen_head.joblib + BERT gốc tải từ HuggingFace (cần Internet lần đầu)
    finetuned -> checkpoints/<ds>_b0_baseline_s42.pt   (B0: baseline)
    improved  -> checkpoints/<ds>_b2_llrd_s42.pt       (B2: warmup/decay + early stop + LLRD)
"""
from __future__ import annotations

import csv
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer
from transformers import logging as hf_logging

hf_logging.set_verbosity_error()

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(os.environ.get("BERT_RESULTS_DIR", ROOT / "bert_results_FULL" / "bert_research_outputs" / "FULL"))
CKPT_DIR = Path(os.environ.get("BERT_CKPT_DIR", ROOT / "bert_weights_FULL" / "bert_research_outputs" / "FULL" / "checkpoints"))
TOK_DIR = RESULTS_DIR / "tokenizers"
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(max(1, os.cpu_count() or 1))

# ---------------------------------------------------------------- config (khớp config.json của notebook)
DATASETS: Dict[str, Dict[str, Any]] = {
    "en": {"ds": "sst2", "title": "SST-2 (English)", "model_name": "google-bert/bert-base-uncased",
           "labels": ["negative", "positive"], "max_length": 128},
    "vi": {"ds": "vsfc", "title": "UIT-VSFC (Tiếng Việt)", "model_name": "google-bert/bert-base-multilingual-cased",
           "labels": ["negative", "neutral", "positive"], "max_length": 128},
}
KINDS = {
    "tfidf": {"label": "TF-IDF + Logistic Regression", "method": "tfidf_lr"},
    "frozen": {"label": "Frozen BERT + Logistic Regression", "method": "frozen"},
    "finetuned": {"label": "Fine-tuned BERT (B0: baseline)", "method": "b0_baseline"},
    "improved": {"label": "Improved BERT (B2: LLRD)", "method": "b2_llrd"},
}

# Câu ví dụ lấy từ phần stress test của notebook
EXAMPLES = {
    "en": [
        "A wonderful, heartfelt film with terrific performances.",
        "A dull, lifeless mess that never finds its footing.",
        "This is not a bad movie at all.",
        "The cast is great, but the script wastes every one of them.",
        "Despite a few clumsy scenes, the film is a delight.",
        "this movie was absolutley fantastic!!!",
        "Oh great, another sequel nobody asked for.",
    ],
    "vi": [
        "thầy giảng bài rất dễ hiểu và nhiệt tình .",
        "phòng học nóng , máy chiếu hỏng liên tục .",
        "bài giảng không hề nhàm chán .",
        "mặc dù lúc đầu hơi khó nhưng cô giảng rất dễ hiểu .",
        "cơ sở vật chất tốt nhưng giảng viên dạy rất chán .",
        "thay giang bai rat de hieu va nhiet tinh .",
        "môn học có 3 tín chỉ .",
    ],
}


def ckpt_path(lang: str, kind: str) -> Path:
    ds = DATASETS[lang]["ds"]
    return {
        "tfidf": CKPT_DIR / f"{ds}_tfidf_lr.joblib",
        "frozen": CKPT_DIR / f"{ds}_frozen_head.joblib",
        "finetuned": CKPT_DIR / f"{ds}_b0_baseline_s{SEED}.pt",
        "improved": CKPT_DIR / f"{ds}_b2_llrd_s{SEED}.pt",
    }[kind]


def normalize_vsfc(text: str) -> str:
    """UIT-VSFC được viết thường và tách dấu câu bằng khoảng trắng ("dễ hiểu , nhiệt tình .")."""
    text = text.lower()
    text = re.sub(r"([.,!?;:()\"'\[\]{}…])", r" \1 ", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------- metrics từ thư mục results
def load_metrics() -> Dict[str, Dict[str, Any]]:
    """Test metrics của đúng checkpoint seed 42 (runs/*.json) + trung bình 3 seed (results_summary.csv)."""
    summary: Dict[tuple, Dict[str, str]] = {}
    csv_path = RESULTS_DIR / "results_summary.csv"
    if csv_path.exists():
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                summary[(row["dataset"], row["method"])] = row
    out: Dict[str, Dict[str, Any]] = {}
    for lang, d in DATASETS.items():
        out[lang] = {}
        for kind, k in KINDS.items():
            info: Dict[str, Any] = {}
            run = RESULTS_DIR / "runs" / f"{d['ds']}__{k['method']}__s{SEED}.json"
            if run.exists():
                r = json.loads(run.read_text(encoding="utf-8"))
                info.update(accuracy=r.get("accuracy"), f1_macro=r.get("f1_macro"),
                            latency_ms_gpu=r.get("latency_ms_bs1"))
            s = summary.get((d["ds"], k["method"]))
            if s:
                info.update(acc_mean=float(s["acc_mean"]), f1m_mean=float(s["f1m_mean"]), n_seeds=int(s["n_seeds"]))
            out[lang][kind] = info
    return out


# ---------------------------------------------------------------- model registry (lazy + cache)
class SentimentModels:
    def __init__(self) -> None:
        self.cache: Dict[tuple, Any] = {}
        self.tokenizers: Dict[str, Any] = {}
        self.lock = threading.Lock()

    def available(self, lang: str) -> Dict[str, bool]:
        return {kind: ckpt_path(lang, kind).exists() for kind in KINDS}

    def tokenizer(self, lang: str):
        if lang not in self.tokenizers:
            src = TOK_DIR / DATASETS[lang]["ds"]
            self.tokenizers[lang] = AutoTokenizer.from_pretrained(src if src.exists() else DATASETS[lang]["model_name"])
        return self.tokenizers[lang]

    def _load(self, lang: str, kind: str):
        d = DATASETS[lang]
        path = ckpt_path(lang, kind)
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy checkpoint: {path}")
        if kind == "tfidf":
            return joblib.load(path)
        if kind == "frozen":
            art = joblib.load(path)
            # Frozen = BERT pre-trained gốc (không fine-tune) -> cần tải trọng số từ HuggingFace Hub.
            try:
                art["enc"] = AutoModel.from_pretrained(art["model_name"]).to(DEVICE).eval()
            except OSError as e:
                raise RuntimeError(f"Frozen BERT cần tải '{art['model_name']}' từ HuggingFace Hub nhưng không kết nối được "
                                   f"(kiểm tra Internet, hoặc tải trước vào cache). Chi tiết: {str(e).splitlines()[0]}") from e
            return art
        # Fine-tuned: dựng kiến trúc từ config đã lưu, nạp state_dict (không cần Internet)
        cfg = AutoConfig.from_pretrained(TOK_DIR / d["ds"], num_labels=len(d["labels"]))
        model = AutoModelForSequenceClassification.from_config(cfg)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        return model.to(DEVICE).eval()

    def get(self, lang: str, kind: str):
        key = (lang, kind)
        with self.lock:
            if key not in self.cache:
                self.cache[key] = self._load(lang, kind)
            return self.cache[key]

    @torch.no_grad()
    def predict(self, lang: str, kind: str, text: str) -> Dict[str, Any]:
        d = DATASETS[lang]
        tok = self.tokenizer(lang)
        model = self.get(lang, kind)
        t0 = time.perf_counter()
        if kind == "tfidf":
            probs = model.predict_proba([text])[0]
        else:
            enc = tok(text, return_tensors="pt", truncation=True, max_length=d["max_length"]).to(DEVICE)
            if kind == "frozen":
                h = model["enc"](**enc).last_hidden_state.float()
                if model["pooling"] == "cls":
                    v = h[:, 0]
                else:
                    m = enc["attention_mask"].unsqueeze(-1)
                    v = (h * m).sum(1) / m.sum(1)
                probs = model["clf"].predict_proba(model["scaler"].transform(v.cpu().numpy()))[0]
            else:
                probs = model(**enc).logits.float().softmax(-1)[0].cpu().numpy()
        latency = 1000 * (time.perf_counter() - t0)
        probs = np.asarray(probs, dtype=float)
        idx = int(probs.argmax())
        return {
            "kind": kind, "model": KINDS[kind]["label"], "label": d["labels"][idx], "confidence": float(probs[idx]),
            "probs": {lab: float(p) for lab, p in zip(d["labels"], probs)}, "latency_ms": latency,
        }


SM = SentimentModels()
METRICS = load_metrics()
app = Flask(__name__)
app.json.ensure_ascii = False


def parse_request():
    data = request.get_json(silent=True) or {}
    lang = data.get("lang", "en")
    text = (data.get("text") or "").strip()
    if lang not in DATASETS:
        return None, (jsonify(error=f"lang phải là một trong {list(DATASETS)}"), 400)
    if not text:
        return None, (jsonify(error="Vui lòng nhập câu cần phân loại."), 400)
    if len(text) > 2000:
        return None, (jsonify(error="Câu quá dài (tối đa 2000 ký tự)."), 400)
    normalized = bool(data.get("normalize")) and lang == "vi"
    if normalized:
        text = normalize_vsfc(text)
    tokens = SM.tokenizer(lang).tokenize(text)
    return {"lang": lang, "text": text, "kind": data.get("model", "improved"), "normalized": normalized,
            "tokens": tokens[: DATASETS[lang]["max_length"] - 2],
            "truncated": len(tokens) > DATASETS[lang]["max_length"] - 2}, None


@app.get("/")
def index():
    return render_template("index.html",
                           datasets={k: {"title": v["title"], "labels": v["labels"], "model_name": v["model_name"]}
                                     for k, v in DATASETS.items()},
                           kinds={k: v["label"] for k, v in KINDS.items()},
                           available={lang: SM.available(lang) for lang in DATASETS},
                           metrics=METRICS, examples=EXAMPLES, device=str(DEVICE))


@app.post("/api/predict")
def api_predict():
    req, err = parse_request()
    if err:
        return err
    if req["kind"] not in KINDS:
        return jsonify(error=f"model phải là một trong {list(KINDS)}"), 400
    try:
        res = SM.predict(req["lang"], req["kind"], req["text"])
    except Exception as e:  # noqa: BLE001 - trả lỗi rõ ràng cho UI
        return jsonify(error=f"{type(e).__name__}: {e}"), 500
    return jsonify(**res, text=req["text"], tokens=req["tokens"], truncated=req["truncated"], normalized=req["normalized"])


@app.post("/api/compare")
def api_compare():
    req, err = parse_request()
    if err:
        return err
    data = request.get_json(silent=True) or {}
    kinds = [k for k in data.get("models", list(KINDS)) if k in KINDS]
    rows = []
    for kind in kinds:
        try:
            rows.append(SM.predict(req["lang"], kind, req["text"]))
        except Exception as e:  # noqa: BLE001
            rows.append({"kind": kind, "model": KINDS[kind]["label"], "error": f"{type(e).__name__}: {e}"})
    return jsonify(results=rows, text=req["text"], tokens=req["tokens"], truncated=req["truncated"],
                   normalized=req["normalized"])


@app.get("/api/health")
def health():
    return jsonify(device=str(DEVICE), results_dir=str(RESULTS_DIR), ckpt_dir=str(CKPT_DIR),
                   available={lang: SM.available(lang) for lang in DATASETS},
                   loaded=[f"{lang}/{kind}" for lang, kind in SM.cache])


if __name__ == "__main__":
    if os.environ.get("PRELOAD", "1") == "1":  # nạp sẵn mô hình chính để lần dự đoán đầu nhanh
        for lang in DATASETS:
            for kind in ("tfidf", "improved"):
                if ckpt_path(lang, kind).exists():
                    print(f"[preload] {lang}/{kind} ...", flush=True)
                    SM.get(lang, kind)
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)), debug=False, threaded=True)
