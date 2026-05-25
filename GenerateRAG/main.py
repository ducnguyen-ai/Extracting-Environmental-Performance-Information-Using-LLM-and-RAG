"""
================================================================================
main.py - Entry point cho OLLAMA LOCAL (không rate limit)
================================================================================

CÁCH CHẠY:
    python main.py predict                       # Chạy LLM hiện tại
    python main.py evaluate                      # Đánh giá từ predictions.json
    python main.py all                           # Predict + Evaluate
    python main.py compare                       # So sánh 3 LLM open-source

YÊU CẦU TRƯỚC KHI CHẠY:
    1. Cài Ollama: https://ollama.com/download
    2. Pull models:
        ollama pull llama3.1:8b
        ollama pull mistral:7b
        ollama pull qwen2.5:7b
    3. Chuẩn bị file input_data.json và ground_truth.json
================================================================================
"""

import json
import sys
import logging
from datetime import datetime

from config import Config
from extractor import GRIYesNoExtractor, PredictionRecord
from evaluator import Evaluator

logging.basicConfig(
    level=logging.INFO, format='[%(asctime)s] %(message)s', datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# 3 model open-source qua Ollama
MODELS_TO_COMPARE = [
    ("llama3.1-8b",  "llama3.1:8b"),   # Meta Llama 3.1 8B - 4.7GB
    ("mistral-7b",   "mistral:7b"),    # Mistral 7B Instruct - 4.1GB
    ("qwen2.5-7b",   "qwen2.5:7b"),    # Alibaba Qwen 2.5 7B - 4.7GB
]


# ==============================================================================
# COMMAND: predict
# ==============================================================================
def cmd_predict():
    print("\n" + "="*70)
    print(f"🚀 PREDICT MODE - Ollama Model: {Config.LLM_MODEL}")
    print("="*70)

    with open(Config.INPUT_JSON, 'r', encoding='utf-8') as f:
        input_data = json.load(f)
    print(f"📚 Loaded {len(input_data)} queries\n")

    extractor = GRIYesNoExtractor()
    predictions = extractor.extract_all(input_data)

    output = [p.to_dict() for p in predictions]
    with open(Config.OUTPUT_PREDICTIONS_JSON, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n✅ Đã lưu {Config.OUTPUT_PREDICTIONS_JSON}")


# ==============================================================================
# COMMAND: evaluate
# ==============================================================================
def cmd_evaluate():
    print("\n" + "="*70)
    print("📊 EVALUATE MODE")
    print("="*70)

    try:
        with open(Config.OUTPUT_PREDICTIONS_JSON, 'r', encoding='utf-8') as f:
            raw = json.load(f)
    except FileNotFoundError:
        print(f"❌ Không tìm thấy {Config.OUTPUT_PREDICTIONS_JSON}")
        print("   Chạy 'python main.py predict' trước.")
        return

    predictions = [PredictionRecord(**r) for r in raw]
    evaluator = Evaluator()
    report = evaluator.evaluate(predictions)
    report.print_summary()
    evaluator.export_csv(report)


# ==============================================================================
# COMMAND: all
# ==============================================================================
def cmd_all():
    cmd_predict()
    cmd_evaluate()


# ==============================================================================
# COMMAND: compare (so sánh 3 model)
# ==============================================================================
def cmd_compare():
    print("\n" + "="*70)
    print("🔬 COMPARE MODE - So sánh 3 LLM open-source qua Ollama")
    print("="*70)

    with open(Config.INPUT_JSON, 'r', encoding='utf-8') as f:
        input_data = json.load(f)
    print(f"📚 Loaded {len(input_data)} queries\n")

    all_results = []

    for tag, model_id in MODELS_TO_COMPARE:
        print(f"\n{'='*60}")
        print(f"🚀 Running: {tag} ({model_id})")
        print(f"{'='*60}")

        # Override config cho run này
        Config.LLM_MODEL = model_id
        Config.OUTPUT_PREDICTIONS_JSON = f"predictions__{tag}.json"
        Config.OUTPUT_EVAL_SUMMARY = f"evaluation_summary__{tag}.csv"
        Config.OUTPUT_EVAL_DETAIL = f"evaluation_detail__{tag}.csv"

        # Check model có sẵn không
        try:
            Config.validate()
        except Exception as e:
            print(f"⚠️  Bỏ qua {tag}: {e}")
            continue

        # Predict
        extractor = GRIYesNoExtractor(model=model_id)
        predictions = extractor.extract_all(input_data)
        with open(Config.OUTPUT_PREDICTIONS_JSON, 'w', encoding='utf-8') as f:
            json.dump([p.to_dict() for p in predictions], f, ensure_ascii=False, indent=2)

        # Evaluate
        evaluator = Evaluator()
        report = evaluator.evaluate(predictions)
        report.print_summary()
        evaluator.export_csv(report)

        all_results.append({
            "Model": tag,
            "Ollama_ID": model_id,
            "Accuracy (%)": round(report.accuracy * 100, 2),
            "Precision (%)": round(report.precision * 100, 2),
            "Recall (%)": round(report.recall * 100, 2),
            "F1 (%)": round(report.f1 * 100, 2),
            "AccDE (%)": round(report.acc_de * 100, 2),
            "TP": report.tp, "FP": report.fp, "TN": report.tn, "FN": report.fn,
        })

    # Bảng so sánh tổng
    if all_results:
        import pandas as pd
        print("\n\n" + "="*78)
        print("📊 BẢNG SO SÁNH 3 LLM OPEN-SOURCE (OLLAMA)")
        print("="*78)
        df = pd.DataFrame(all_results)
        print(df.to_string(index=False))

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = f"llm_comparison_{ts}.csv"
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"\n✅ Đã lưu {out}")


# ==============================================================================
# CLI ROUTER
# ==============================================================================
HELP = """
GRI Yes/No Extraction Pipeline (Ollama LOCAL)

CÁCH DÙNG:
    python main.py predict       # Chạy 1 LLM (model trong config.py)
    python main.py evaluate      # Đánh giá
    python main.py all           # Cả 2
    python main.py compare       # So sánh 3 LLM open-source

CHỈNH MODEL:
    Mở config.py, sửa LLM_MODEL hoặc dùng `compare` để chạy cả 3.
"""


def main():
    if len(sys.argv) < 2:
        print(HELP)
        return

    cmd = sys.argv[1].lower()
    handlers = {
        "predict": cmd_predict, "evaluate": cmd_evaluate,
        "all": cmd_all, "compare": cmd_compare,
    }
    handler = handlers.get(cmd)
    if not handler:
        print(f"❌ Lệnh không hợp lệ: {cmd}")
        print(HELP)
        return

    # Validate (trừ compare vì compare tự validate từng model)
    if cmd != "compare":
        try:
            Config.validate()
        except Exception as e:
            print(f"❌ Lỗi config: {e}")
            return

    handler()


if __name__ == "__main__":
    main()
