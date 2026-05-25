"""
================================================================================
generation_evaluator.py - RAGAS-style metrics cho Answer Generation
================================================================================
Đo CHẤT LƯỢNG VĂN BẢN do LLM sinh ra (evidence + reasoning).

3 METRICS (theo paper RAGAS - Es et al. 2023):
    [1] Faithfulness        - LLM có bịa thông tin không (% claims có trong context)
    [2] Answer Relevancy    - Câu trả lời có liên quan câu hỏi không
    [3] Semantic Similarity - Evidence của LLM có giống GT không (BERTScore-style)

LƯU Ý IMPLEMENTATION:
    - RAGAS gốc dùng GPT-4 làm judge (tốn tiền, phụ thuộc API).
    - Phiên bản này dùng TF-IDF cosine similarity → đơn giản, reproducible,
      có paper backing (Manning et al. 2008, Robertson & Zaragoza 2009).
    - Phù hợp với task IE chuyên ngành, không cần judge LLM.

PAPER BACKING:
    - RAGAS Framework: Es et al. (2023) "RAGAS: Automated Evaluation of RAG"
    - Faithfulness:    Es et al. (2023) Section 3.1
    - Answer Relevancy: Es et al. (2023) Section 3.2
    - BERTScore:       Zhang et al. (2020) "BERTScore: Evaluating Text Generation"
    - TF-IDF Cosine:   Manning et al. (2008) "Introduction to Information Retrieval"
================================================================================
"""

import re
import json
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import Config
from extractor import PredictionRecord

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s')
logger = logging.getLogger(__name__)


# ==============================================================================
# HELPER - Vietnamese text preprocessing
# ==============================================================================
def preprocess_vi(text: str) -> str:
    """Chuẩn hóa text tiếng Việt cho TF-IDF."""
    if not text:
        return ""
    text = str(text).lower()
    # Giữ chữ + số + một số ký tự tiếng Việt
    text = re.sub(r'[^\w\s%]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def tfidf_cosine_similarity(text1: str, text2: str) -> float:
    """
    Tính cosine similarity giữa 2 đoạn text bằng TF-IDF.
    Dùng cho metrics dựa trên semantic similarity.
    """
    text1 = preprocess_vi(text1)
    text2 = preprocess_vi(text2)
    if not text1 or not text2:
        return 0.0
    try:
        vec = TfidfVectorizer().fit_transform([text1, text2])
        sim = cosine_similarity(vec[0:1], vec[1:2])[0][0]
        return float(sim)
    except Exception:
        return 0.0


# ==============================================================================
# REPORT
# ==============================================================================
@dataclass
class GenerationReport:
    """Báo cáo metrics chất lượng answer generation."""
    faithfulness_scores: List[float] = field(default_factory=list)
    answer_relevancy_scores: List[float] = field(default_factory=list)
    semantic_similarity_scores: List[float] = field(default_factory=list)
    bertscore_f1_scores: List[float] = field(default_factory=list)  # MỚI
    per_query: List[Dict] = field(default_factory=list)

    @property
    def avg_faithfulness(self) -> float:
        if not self.faithfulness_scores:
            return 0.0
        return sum(self.faithfulness_scores) / len(self.faithfulness_scores)

    @property
    def avg_answer_relevancy(self) -> float:
        if not self.answer_relevancy_scores:
            return 0.0
        return sum(self.answer_relevancy_scores) / len(self.answer_relevancy_scores)

    @property
    def avg_semantic_similarity(self) -> float:
        if not self.semantic_similarity_scores:
            return 0.0
        return sum(self.semantic_similarity_scores) / len(self.semantic_similarity_scores)

    @property
    def avg_bertscore_f1(self) -> float:
        """BERTScore F1 trung bình (chỉ tính nếu có scores)."""
        if not self.bertscore_f1_scores:
            return 0.0
        return sum(self.bertscore_f1_scores) / len(self.bertscore_f1_scores)

    def print_summary(self):
        print("\n" + "="*72)
        print("📊 ANSWER GENERATION METRICS (RAGAS + BERTScore)")
        print("="*72)

        print(f"\n[Tier 3 - Generation Quality]")
        print(f"  Faithfulness          = {self.avg_faithfulness*100:.2f}%")
        print(f"      → % value LLM trích có thật trong contexts (chống bịa)")
        print(f"  Answer Relevancy      = {self.avg_answer_relevancy*100:.2f}%")
        print(f"      → Mức độ câu trả lời (evidence) liên quan đến query")
        print(f"  Semantic Similarity   = {self.avg_semantic_similarity*100:.2f}% (TF-IDF cosine)")
        print(f"      → So sánh nhanh evidence với GT (lexical)")

        if self.bertscore_f1_scores:
            print(f"  BERTScore F1          = {self.avg_bertscore_f1*100:.2f}% (XLM-RoBERTa)")
            print(f"      → So sánh semantic chuẩn paper (Zhang 2020)")
        else:
            print(f"  BERTScore F1          = N/A (chưa cài bert-score: pip install bert-score)")

        print(f"\n[Paper Sources]")
        print(f"  RAGAS:      Es et al. (2023) arXiv:2309.15217")
        print(f"  BERTScore:  Zhang et al. (2020) ICLR - bert-score lib")
        print(f"  TF-IDF:     Manning et al. (2008) IR Textbook")
        print("="*72)


# ==============================================================================
# GENERATION EVALUATOR
# ==============================================================================
class GenerationEvaluator:
    """Evaluator cho chất lượng văn bản LLM sinh ra (RAGAS-style + BERTScore)."""

    def __init__(self, input_data_path: str = Config.INPUT_JSON,
                 gt_path: str = Config.GROUND_TRUTH_JSON,
                 use_bertscore: bool = True):
        # Load contexts gốc (để tính Faithfulness)
        with open(input_data_path, 'r', encoding='utf-8') as f:
            input_data = json.load(f)
        self.contexts_by_qid = {item['query_id']: item['top_k_contexts']
                                for item in input_data}
        self.query_by_qid = {item['query_id']: item['query'] for item in input_data}

        # Load ground truth (để tính Semantic Similarity)
        with open(gt_path, 'r', encoding='utf-8') as f:
            gt_data = json.load(f)
        self.gt_by_qid = {item['query_id']: item for item in gt_data}

        # Detect bert-score
        self.bertscore_available = False
        if use_bertscore:
            try:
                from bert_score import score as _bs_score
                self._bs_score = _bs_score
                self.bertscore_available = True
                logger.info("✅ BERTScore sẵn sàng (XLM-RoBERTa multilingual)")
            except ImportError:
                logger.warning("⚠️ bert-score chưa cài. Bỏ qua BERTScore. "
                              "Cài: pip install bert-score")
                self.bertscore_available = False

    # ----- METRIC 1: FAITHFULNESS -----
    def _faithfulness(self, pred: PredictionRecord) -> float:
        """
        Faithfulness = % value LLM trích có xuất hiện trong contexts gốc.
        Cao = LLM không bịa, trung thực với contexts.
        Thấp = LLM bịa nhiều value.

        Theo paper RAGAS (Es et al. 2023, Section 3.1):
            Faithfulness = |claims supported by context| / |total claims|

        Áp dụng cho task IE: claims = values.
        """
        values = pred.values or []
        if not values:
            # Nếu answer=no, không có value → không đo được, return 1.0
            return 1.0

        contexts = self.contexts_by_qid.get(pred.query_id, [])
        all_context_text = " ".join(
            c.get('text', '') if isinstance(c, dict) else str(c)
            for c in contexts
        )
        normalized_context = preprocess_vi(all_context_text)

        # Tìm tất cả số trong context
        numbers_in_context = set()
        for m in re.findall(r'\d+(?:[.,]\d+)*', all_context_text):
            normalized = re.sub(r'[.,\s]', '', m)
            if normalized:
                numbers_in_context.add(normalized)

        supported = 0
        for v in values:
            val_str = str(v.get('value', '')).strip()
            if not val_str:
                continue
            normalized_val = re.sub(r'[.,\s]', '', val_str.lower())
            if normalized_val in numbers_in_context:
                supported += 1

        return supported / len(values) if values else 1.0

    # ----- METRIC 2: ANSWER RELEVANCY -----
    def _answer_relevancy(self, pred: PredictionRecord) -> float:
        """
        Answer Relevancy = Cosine similarity giữa câu hỏi và câu trả lời.
        Cao = trả lời đúng trọng tâm.
        Thấp = trả lời lạc đề.

        Theo paper RAGAS (Es et al. 2023, Section 3.2):
            Tính similarity giữa generated answer và original query.

        Implementation: TF-IDF cosine giữa query và (evidence + values).
        """
        query = self.query_by_qid.get(pred.query_id, "")
        if not query:
            return 0.0

        # Build "answer text" từ evidence + values + reasoning
        answer_parts = []
        if pred.evidence:
            answer_parts.append(pred.evidence)
        for v in (pred.values or []):
            answer_parts.append(f"{v.get('value', '')} {v.get('unit', '')}")
        if pred.reasoning:
            answer_parts.append(pred.reasoning[:200])  # Giới hạn reasoning

        answer_text = " ".join(answer_parts)
        if not answer_text.strip():
            return 0.0

        return tfidf_cosine_similarity(query, answer_text)

    # ----- METRIC 3: SEMANTIC SIMILARITY (BERTScore-style) -----
    def _semantic_similarity(self, pred: PredictionRecord) -> float:
        """
        Semantic Similarity = Similarity giữa pred values và GT values.
        Đây là phiên bản đơn giản hóa của BERTScore.

        Theo paper BERTScore (Zhang et al. 2020):
            Tính cosine similarity của embeddings giữa pred và reference.

        Implementation: TF-IDF cosine (thay BERT embedding) cho nhanh + reproducible.
        """
        gt = self.gt_by_qid.get(pred.query_id)
        if not gt:
            return 0.0

        gt_values = gt['ground_truth'].get('values', [])

        # Build text representation
        pred_text = " ".join(
            f"{v.get('value', '')} {v.get('unit', '')} {v.get('year', '')}"
            for v in (pred.values or [])
        )
        gt_text = " ".join(
            f"{v.get('value', '')} {v.get('unit', '')} {v.get('year', '')}"
            for v in gt_values
        )

        # Edge cases
        if not pred_text.strip() and not gt_text.strip():
            return 1.0  # Cả 2 đều rỗng (answer=no) → match hoàn hảo
        if not pred_text.strip() or not gt_text.strip():
            return 0.0  # 1 bên rỗng, 1 bên có → mismatch

        return tfidf_cosine_similarity(pred_text, gt_text)

    # ----- BERTSCORE F1 (batch tính cho tất cả pred cùng lúc) -----
    def _compute_bertscore_batch(self, predictions: List[PredictionRecord]) -> List[float]:
        """
        Tính BERTScore F1 cho TẤT CẢ predictions cùng lúc (batch).
        Nhanh hơn nhiều so với tính từng cái.

        Theo paper Zhang et al. (2020):
            BERTScore P/R/F1 dựa trên cosine similarity của BERT embeddings.
            Token-level greedy matching giữa pred và reference.

        Dùng model: xlm-roberta-base (multilingual, hỗ trợ tiếng Việt).
        """
        if not self.bertscore_available:
            return [0.0] * len(predictions)

        # Build pred_texts và gt_texts cho tất cả queries
        pred_texts = []
        gt_texts = []
        valid_indices = []  # track query nào có cả 2 text không rỗng

        for i, pred in enumerate(predictions):
            gt = self.gt_by_qid.get(pred.query_id)
            if not gt:
                pred_texts.append("")
                gt_texts.append("")
                continue

            gt_values = gt['ground_truth'].get('values', [])

            pred_text = " ".join(
                f"{v.get('value', '')} {v.get('unit', '')} {v.get('year', '')}"
                for v in (pred.values or [])
            ).strip()
            gt_text = " ".join(
                f"{v.get('value', '')} {v.get('unit', '')} {v.get('year', '')}"
                for v in gt_values
            ).strip()

            pred_texts.append(pred_text)
            gt_texts.append(gt_text)
            if pred_text and gt_text:
                valid_indices.append(i)

        scores = [0.0] * len(predictions)

        # Edge case: cả 2 đều rỗng → match 1.0
        for i in range(len(predictions)):
            if not pred_texts[i] and not gt_texts[i]:
                scores[i] = 1.0

        # Chỉ batch compute các queries có cả 2 text non-empty
        if not valid_indices:
            return scores

        try:
            valid_preds = [pred_texts[i] for i in valid_indices]
            valid_gts = [gt_texts[i] for i in valid_indices]

            logger.info(f"🔄 Đang tính BERTScore cho {len(valid_preds)} pairs "
                       f"(lần đầu sẽ download model ~1.1GB)...")

            # XLM-RoBERTa hỗ trợ tiếng Việt
            P, R, F1 = self._bs_score(
                valid_preds, valid_gts,
                lang="vi",
                model_type="xlm-roberta-base",
                verbose=False,
                rescale_with_baseline=False,
            )

            # Map về vị trí gốc
            for j, idx in enumerate(valid_indices):
                scores[idx] = float(F1[j].item())

            logger.info(f"✅ BERTScore xong: avg F1 = {sum(scores)/len(scores):.4f}")
        except Exception as e:
            logger.error(f"❌ Lỗi BERTScore: {e}")

        return scores

    # ----- MAIN EVALUATE -----
    def evaluate(self, predictions: List[PredictionRecord]) -> GenerationReport:
        report = GenerationReport()

        # Tính 3 metrics gốc (per-query)
        for pred in predictions:
            faith = self._faithfulness(pred)
            relev = self._answer_relevancy(pred)
            sim = self._semantic_similarity(pred)

            report.faithfulness_scores.append(faith)
            report.answer_relevancy_scores.append(relev)
            report.semantic_similarity_scores.append(sim)

            report.per_query.append({
                "query_id": pred.query_id,
                "answer": pred.answer,
                "n_values": len(pred.values or []),
                "faithfulness": round(faith, 4),
                "answer_relevancy": round(relev, 4),
                "semantic_similarity": round(sim, 4),
            })

        # Tính BERTScore (batch - hiệu quả hơn)
        if self.bertscore_available:
            bertscore_f1 = self._compute_bertscore_batch(predictions)
            report.bertscore_f1_scores = bertscore_f1

            # Update per-query
            for i, score in enumerate(bertscore_f1):
                report.per_query[i]["bertscore_f1"] = round(score, 4)

        return report

    def export_csv(self, report: GenerationReport, output_path: str):
        """Xuất CSV chi tiết per-query."""
        df = pd.DataFrame(report.per_query)
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        logger.info(f"✅ Đã lưu {output_path}")


# ==============================================================================
# CLI - chạy standalone
# ==============================================================================
def run_generation_evaluation(predictions_path: str, output_csv: str = None):
    """Đọc predictions từ JSON và tính generation metrics."""
    with open(predictions_path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    predictions = [PredictionRecord(**r) for r in raw]

    evaluator = GenerationEvaluator()
    report = evaluator.evaluate(predictions)
    report.print_summary()

    if output_csv:
        evaluator.export_csv(report, output_csv)

    return report


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Cách dùng: python generation_evaluator.py <predictions.json> [output.csv]")
        sys.exit(1)
    pred_path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else "generation_metrics.csv"
    run_generation_evaluation(pred_path, out_path)
