"""
================================================================================
compare.py - So sánh 3 LLM open-source và xuất CSV chi tiết
================================================================================
CÁCH CHẠY:
    python compare.py            # Chạy cả 3 model + tạo CSV so sánh

OUTPUT:
    - predictions__<model>.json          (kết quả từng model)
    - evaluation_summary__<model>.csv    (8 metrics cho từng model)
    - evaluation_detail__<model>.csv     (chi tiết per-query từng model)
    - llm_comparison_<timestamp>.csv     (BẢNG TỔNG SO SÁNH 3 MODEL)
    - llm_comparison_markdown.txt        (Bảng dạng Markdown để paste vào báo cáo)
================================================================================
"""

import json
import logging
import time
from datetime import datetime
from typing import List, Dict

import pandas as pd

from config import Config
from extractor import GRIYesNoExtractor, PredictionRecord
from evaluator import Evaluator

logging.basicConfig(
    level=logging.INFO, format='[%(asctime)s] %(message)s', datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


# ==============================================================================
# CẤU HÌNH 3 MODEL SO SÁNH
# ==============================================================================
MODELS_TO_COMPARE = [
    ("llama3.1-8b",  "llama3.1:8b",   "Meta Llama 3.1 8B"),
    ("mistral-7b",   "mistral:7b",    "Mistral 7B Instruct"),
    ("qwen2.5-7b",   "qwen2.5:7b",    "Alibaba Qwen 2.5 7B"),
]


# ==============================================================================
# CHẠY 1 MODEL
# ==============================================================================
def run_one_model(tag: str, model_id: str, model_name: str,
                  input_data: List[Dict]) -> Dict:
    """
    Chạy 1 model: predict → evaluate → trả về dict kết quả.
    """
    print(f"\n{'='*70}")
    print(f"🚀 Running: {model_name} ({model_id})")
    print(f"{'='*70}")

    # Override config cho run này
    Config.LLM_MODEL = model_id
    Config.OUTPUT_PREDICTIONS_JSON = f"predictions__{tag}.json"
    Config.OUTPUT_EVAL_SUMMARY = f"evaluation_summary__{tag}.csv"
    Config.OUTPUT_EVAL_DETAIL = f"evaluation_detail__{tag}.csv"

    # Validate model có sẵn không
    try:
        Config.validate()
    except Exception as e:
        print(f"⚠️  Bỏ qua {tag}: {e}")
        return None

    # ----- PREDICT -----
    t_start = time.time()
    extractor = GRIYesNoExtractor(model=model_id)
    predictions = extractor.extract_all(input_data)
    elapsed_predict = time.time() - t_start

    with open(Config.OUTPUT_PREDICTIONS_JSON, 'w', encoding='utf-8') as f:
        json.dump([p.to_dict() for p in predictions], f, ensure_ascii=False, indent=2)
    logger.info(f"✅ Đã lưu {Config.OUTPUT_PREDICTIONS_JSON}")

    # ----- EVALUATE -----
    evaluator = Evaluator()
    report = evaluator.evaluate(predictions)
    report.print_summary()
    evaluator.export_csv(report)

    # ----- DISCLOSURE SCORING (Phase 2) -----
    from disclosure_scorer import DisclosureScorer
    disc_scorer = DisclosureScorer()
    disc_report = disc_scorer.score(predictions)
    disc_report.print_summary()
    disc_scorer.export_csv(disc_report, f"disclosure__{tag}.csv")

    # ----- GENERATION EVALUATION - RAGAS (Phase 3) -----
    from generation_evaluator import GenerationEvaluator
    gen_eval = GenerationEvaluator()
    gen_report = gen_eval.evaluate(predictions)
    gen_report.print_summary()
    gen_eval.export_csv(gen_report, f"generation__{tag}.csv")

    # Trả về dict tổng hợp
    return {
        "Model (Tên ngắn)": tag,
        "Model (Tên đầy đủ)": model_name,
        "Ollama ID": model_id,
        "Số queries": len(input_data),
        "Thời gian chạy (s)": round(elapsed_predict, 1),
        # Stage 1
        "Accuracy (%)": round(report.accuracy * 100, 2),
        "Precision (%)": round(report.precision * 100, 2),
        "Recall (%)": round(report.recall * 100, 2),
        "F1 (%)": round(report.f1 * 100, 2),
        # Stage 2
        "Value Precision (%)": round(report.value_precision * 100, 2),
        "Value Recall (%)": round(report.value_recall * 100, 2),
        "Value F1 (%)": round(report.value_f1 * 100, 2),
        "AccDE (%)": round(report.acc_de * 100, 2),
        # Disclosure (Phase 2)
        "Disclosure Score": round(disc_report.overall_score, 4),
        "Quantitative Ratio (%)": round(disc_report.quantitative_ratio * 100, 2),
        "L0 (No)": disc_report.level_counts[0],
        "L1 (General)": disc_report.level_counts[1],
        "L2 (Non-Quant)": disc_report.level_counts[2],
        "L3 (Quant)": disc_report.level_counts[3],
        # Generation - RAGAS (Phase 3)
        "Faithfulness (%)": round(gen_report.avg_faithfulness * 100, 2),
        "Answer Relevancy (%)": round(gen_report.avg_answer_relevancy * 100, 2),
        "Semantic Similarity (%)": round(gen_report.avg_semantic_similarity * 100, 2),
        "BERTScore F1 (%)": round(gen_report.avg_bertscore_f1 * 100, 2),
        # Confusion matrix
        "TP": report.tp, "FP": report.fp, "TN": report.tn, "FN": report.fn,
        "TP_value": report.tp_value, "FP_value": report.fp_value, "FN_value": report.fn_value,
    }


# ==============================================================================
# XUẤT BẢNG MARKDOWN (để paste vào báo cáo Word)
# ==============================================================================
def to_markdown_table(df: pd.DataFrame, columns: List[str]) -> str:
    """Chuyển DataFrame sang Markdown table cho dễ paste vào báo cáo."""
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = []
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(str(r[c]) for c in columns) + " |")
    return "\n".join([header, sep] + rows)


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    print("\n" + "="*78)
    print("🔬 SO SÁNH 3 LLM OPEN-SOURCE QUA OLLAMA")
    print("="*78)

    # Load input data
    with open(Config.INPUT_JSON, 'r', encoding='utf-8') as f:
        input_data = json.load(f)
    print(f"📚 Loaded {len(input_data)} queries từ {Config.INPUT_JSON}\n")

    # Chạy từng model
    all_results = []
    for tag, model_id, model_name in MODELS_TO_COMPARE:
        result = run_one_model(tag, model_id, model_name, input_data)
        if result:
            all_results.append(result)

    if not all_results:
        print("❌ Không có model nào chạy được. Kiểm tra Ollama và `ollama list`.")
        return

    # ==========================================================================
    # XUẤT CSV TỔNG HỢP
    # ==========================================================================
    df = pd.DataFrame(all_results)

    # In bảng ra console
    print("\n\n" + "="*100)
    print("📊 BẢNG SO SÁNH TỔNG HỢP 3 LLM (FULL)")
    print("="*100)
    # In gọn (chỉ các cột metric chính)
    main_cols = ["Model (Tên ngắn)", "Accuracy (%)", "Precision (%)", "Recall (%)",
                 "F1 (%)", "Value F1 (%)", "AccDE (%)", "Thời gian chạy (s)"]
    print(df[main_cols].to_string(index=False))

    # Lưu CSV đầy đủ
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_full = f"llm_comparison_{ts}.csv"
    df.to_csv(csv_full, index=False, encoding="utf-8-sig")
    print(f"\n✅ Đã lưu {csv_full} (đầy đủ 17 cột)")

    # Lưu CSV ngắn (chỉ các cột chính để paste báo cáo)
    csv_short = f"llm_comparison_short_{ts}.csv"
    df[main_cols].to_csv(csv_short, index=False, encoding="utf-8-sig")
    print(f"✅ Đã lưu {csv_short} (rút gọn để paste báo cáo)")

    # Lưu bảng Markdown
    md_table = to_markdown_table(df, main_cols)
    md_file = f"llm_comparison_markdown_{ts}.txt"
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Bảng so sánh 3 LLM open-source\n\n")
        f.write(md_table)
        f.write("\n\n## Bảng đầy đủ\n\n")
        f.write(to_markdown_table(df, list(df.columns)))
    print(f"✅ Đã lưu {md_file} (bảng Markdown để paste báo cáo)")

    # ==========================================================================
    # IN BEST MODEL
    # ==========================================================================
    print("\n" + "="*78)
    print("🏆 PHÂN TÍCH MODEL TỐT NHẤT")
    print("="*78)
    best_acc = df.loc[df["Accuracy (%)"].idxmax()]
    best_f1 = df.loc[df["F1 (%)"].idxmax()]
    best_value_f1 = df.loc[df["Value F1 (%)"].idxmax()]
    fastest = df.loc[df["Thời gian chạy (s)"].idxmin()]

    print(f"  • Accuracy cao nhất:    {best_acc['Model (Tên đầy đủ)']:30s} ({best_acc['Accuracy (%)']}%)")
    print(f"  • F1 cao nhất (Yes/No): {best_f1['Model (Tên đầy đủ)']:30s} ({best_f1['F1 (%)']}%)")
    print(f"  • Value F1 cao nhất:    {best_value_f1['Model (Tên đầy đủ)']:30s} ({best_value_f1['Value F1 (%)']}%)")
    print(f"  • Nhanh nhất:           {fastest['Model (Tên đầy đủ)']:30s} ({fastest['Thời gian chạy (s)']}s)")
    print("="*78)


if __name__ == "__main__":
    main()
