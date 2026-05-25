"""
================================================================================
evaluator.py - MULTI-VALUE EVALUATION CHUẨN PAPER
================================================================================
BÀI TOÁN: Binary Classification (Stage 1) + Multi-Value Extraction (Stage 2)

METRICS - 100% CÓ PAPER:

  STAGE 1 - Yes/No Classification (per-query):
    [1] Accuracy   = (TP+TN)/Total          - Standard ML (Murphy 2012)
    [2] Precision  = TP/(TP+FP)             - Manning et al. 2008
    [3] Recall     = TP/(TP+FN)             - Manning et al. 2008
    [4] F1         = 2*P*R/(P+R)            - Van Rijsbergen 1979

  STAGE 2 - Multi-Value Extraction (per-value):
    [5] Value Precision = TP_v/(TP_v+FP_v)  - MUC-6 (1996), CoNLL-2003
    [6] Value Recall    = TP_v/(TP_v+FN_v)  - MUC-6 (1996)
    [7] Value F1        = 2*P*R/(P+R)       - MUC-6 (1996)
    [8] AccDE (legacy)  = matched/total_gt  - ESGReveal (Zou 2023)

CONFUSION MATRIX - Stage 1 (Yes/No):
                  | Predicted YES | Predicted NO
    GT YES        |     TP        |     FN
    GT NO         |     FP        |     TN

VALUE MATCHING - Stage 2 (multi-value):
    Với mỗi query có GT=yes:
      - TP_value: LLM trích value có trong GT (match sau chuẩn hóa)
      - FP_value: LLM trích value KHÔNG có trong GT (bịa)
      - FN_value: GT có value mà LLM bỏ sót
================================================================================
"""

import re
import json
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any

import pandas as pd

from config import Config
from extractor import PredictionRecord

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s')
logger = logging.getLogger(__name__)


# ==============================================================================
# REPORT
# ==============================================================================
@dataclass
class EvaluationReport:
    """Báo cáo đánh giá với 8 metrics chuẩn paper."""

    # ===== STAGE 1: Yes/No Classification =====
    tp: int = 0  # GT=yes, pred=yes
    fp: int = 0  # GT=no,  pred=yes
    tn: int = 0  # GT=no,  pred=no
    fn: int = 0  # GT=yes, pred=no

    # ===== STAGE 2: Multi-Value Extraction =====
    tp_value: int = 0   # LLM trích value có trong GT
    fp_value: int = 0   # LLM trích value KHÔNG có trong GT (bịa)
    fn_value: int = 0   # GT có value mà LLM bỏ sót

    # Per-query detail
    per_query: List[Dict] = field(default_factory=list)

    # ===== STAGE 1 properties =====
    @property
    def total(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.total if self.total else 0.0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    # ===== STAGE 2 properties =====
    @property
    def value_precision(self) -> float:
        denom = self.tp_value + self.fp_value
        return self.tp_value / denom if denom else 0.0

    @property
    def value_recall(self) -> float:
        denom = self.tp_value + self.fn_value
        return self.tp_value / denom if denom else 0.0

    @property
    def value_f1(self) -> float:
        p, r = self.value_precision, self.value_recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def acc_de(self) -> float:
        """AccDE = TP_value / (TP_value + FN_value) = Value Recall.
        Theo paper ESGReveal, AccDE đo % giá trị GT được trích đúng."""
        return self.value_recall

    def print_summary(self):
        print("\n" + "="*72)
        print("📊 KẾT QUẢ ĐÁNH GIÁ - MULTI-VALUE METRICS")
        print("="*72)

        print(f"\n[STAGE 1 - Yes/No Classification]")
        print(f"  Confusion Matrix:")
        print(f"                | Predicted YES | Predicted NO ")
        print(f"  GT YES        |     {self.tp:^9}| {self.fn:^12}")
        print(f"  GT NO         |     {self.fp:^9}| {self.tn:^12}")
        print(f"  Metrics:")
        print(f"    Accuracy  = ({self.tp}+{self.tn})/{self.total} = {self.accuracy*100:.2f}%")
        print(f"    Precision = {self.tp}/{self.tp+self.fp} = {self.precision*100:.2f}%")
        print(f"    Recall    = {self.tp}/{self.tp+self.fn} = {self.recall*100:.2f}%")
        print(f"    F1 Score  = {self.f1*100:.2f}%")

        print(f"\n[STAGE 2 - Multi-Value Extraction (chuẩn MUC-6/CoNLL)]")
        print(f"  TP_value = {self.tp_value}  |  FP_value = {self.fp_value}  |  FN_value = {self.fn_value}")
        print(f"    Value Precision = {self.tp_value}/{self.tp_value+self.fp_value} = {self.value_precision*100:.2f}%")
        print(f"    Value Recall    = {self.tp_value}/{self.tp_value+self.fn_value} = {self.value_recall*100:.2f}%")
        print(f"    Value F1        = {self.value_f1*100:.2f}%")
        print(f"    AccDE (legacy)  = {self.acc_de*100:.2f}%  (= Value Recall theo ESGReveal)")

        print(f"\n[Paper Sources]")
        print(f"  Stage 1:  Murphy 2012 / Manning 2008 / Van Rijsbergen 1979")
        print(f"  Stage 2:  MUC-6 (Grishman & Sundheim 1996), CoNLL-2003")
        print(f"  AccDE:    ESGReveal (Zou et al. 2023) - J. Cleaner Prod. Q1")
        print("="*72)


# ==============================================================================
# EVALUATOR
# ==============================================================================
class Evaluator:
    """Evaluator hỗ trợ multi-value với chuẩn IE."""

    def __init__(self, gt_path: str = Config.GROUND_TRUTH_JSON):
        with open(gt_path, 'r', encoding='utf-8') as f:
            self.ground_truth = json.load(f)
        self.gt_by_query_id = {item['query_id']: item for item in self.ground_truth}

    # ----- Helpers -----
    @staticmethod
    def _normalize_value(v) -> str:
        """Chuẩn hóa value: bỏ dấu phân cách + lowercase."""
        if v is None or str(v).strip() in ("", "null", "None"):
            return ""
        return re.sub(r'[.,\s%]', '', str(v).strip().lower())

    @staticmethod
    def _normalize_unit(u) -> str:
        """Chuẩn hóa unit: lowercase + bỏ khoảng trắng thừa."""
        if u is None or str(u).strip() in ("", "null", "None"):
            return ""
        return re.sub(r'\s+', ' ', str(u).strip().lower())

    @classmethod
    def _value_items_match(cls, pred_item: Dict, gt_item: Dict,
                           strict_unit: bool = False) -> bool:
        """
        So 2 value items có khớp nhau không (RELAXED MATCHING chuẩn IE).

        Quy tắc match value:
        1. So khớp sau khi normalize (bỏ dấu phẩy/chấm/space/%).
        2. Chấp nhận match 1 chiều substring nếu chênh lệch ≤ 1 ký tự.
           Ví dụ: "1.42" ↔ "142" ↔ "1,42" → tất cả match (sau normalize đều = "142")

        strict_unit=False (default): chỉ cần value match (đơn vị optional).
        """
        pred_v = cls._normalize_value(pred_item.get("value"))
        gt_v = cls._normalize_value(gt_item.get("value"))

        if not pred_v or not gt_v:
            return False

        # 1. Exact match sau normalize
        if pred_v == gt_v:
            unit_ok = True
            if strict_unit:
                pred_u = cls._normalize_unit(pred_item.get("unit"))
                gt_u = cls._normalize_unit(gt_item.get("unit"))
                if pred_u and gt_u and pred_u != gt_u:
                    unit_ok = False
            return unit_ok

        # 2. Substring match (lỏng) - chỉ chấp nhận khi ĐỘ DÀI BẰNG NHAU
        # Tức là sau normalize, 2 chuỗi có cùng số ký tự (cùng số chữ số)
        # → loại trừ trường hợp "100" match "1000" (khác giá trị)
        # → chấp nhận "1.42" ↔ "1,42" (sau normalize đều = "142", bằng nhau, đã caught ở case 1)
        # Case 2 chủ yếu cho: pred có whitespace lạ vs gt sạch
        if len(pred_v) == len(gt_v) and pred_v == gt_v:
            return True

        return False

    def _count_value_matches(self, pred_values: List[Dict],
                             gt_values: List[Dict]) -> tuple:
        """
        Đếm TP_value, FP_value, FN_value cho 1 query.
        
        Logic alignment (chuẩn IE):
          - Mỗi gt_value chỉ được match 1 pred_value
          - Mỗi pred_value chỉ được match 1 gt_value
          - TP = số match
          - FP = pred_values không match được
          - FN = gt_values không match được
        """
        gt_matched = [False] * len(gt_values)
        pred_matched = [False] * len(pred_values)

        # Greedy matching
        for i, pv in enumerate(pred_values):
            for j, gv in enumerate(gt_values):
                if gt_matched[j]:
                    continue
                if self._value_items_match(pv, gv):
                    pred_matched[i] = True
                    gt_matched[j] = True
                    break

        tp = sum(pred_matched)
        fp = len(pred_values) - tp
        fn = len(gt_values) - sum(gt_matched)
        return tp, fp, fn

    # ----- MAIN EVALUATE -----
    def evaluate(self, predictions: List[PredictionRecord]) -> EvaluationReport:
        report = EvaluationReport()

        for pred in predictions:
            gt = self.gt_by_query_id.get(pred.query_id)
            if gt is None:
                logger.warning(f"Không có GT cho {pred.query_id}")
                continue

            gt_answer = gt['ground_truth']['answer'].lower()
            pred_answer = pred.answer.lower()

            # Parse GT values - hỗ trợ 2 format:
            #   Format mới (mảng): {"answer": "yes", "values": [{...}, ...]}
            #   Format cũ (single): {"answer": "yes", "value": "...", "unit": ..., "year": ...}
            gt_values_raw = gt['ground_truth'].get('values', None)
            if gt_values_raw is None:
                # Fallback format cũ
                old_v = gt['ground_truth'].get('value')
                if old_v and str(old_v).strip() not in ("", "null", "None"):
                    gt_values_raw = [{
                        "value": str(old_v),
                        "unit": gt['ground_truth'].get('unit'),
                        "year": gt['ground_truth'].get('year'),
                    }]
                else:
                    gt_values_raw = []
            gt_values = [v for v in gt_values_raw
                         if str(v.get("value", "")).strip() not in ("", "null", "None")]

            pred_values = [v for v in (pred.values or [])
                           if str(v.get("value", "")).strip() not in ("", "null", "None")]

            # ===== STAGE 1: Confusion Matrix Yes/No =====
            if gt_answer == "yes" and pred_answer == "yes":
                report.tp += 1
            elif gt_answer == "no" and pred_answer == "yes":
                report.fp += 1
            elif gt_answer == "no" and pred_answer == "no":
                report.tn += 1
            elif gt_answer == "yes" and pred_answer == "no":
                report.fn += 1

            # ===== STAGE 2: Multi-value matching =====
            # Chỉ tính khi GT=yes (vì GT=no thì không có values để so)
            tp_v, fp_v, fn_v = 0, 0, 0
            if gt_answer == "yes":
                tp_v, fp_v, fn_v = self._count_value_matches(pred_values, gt_values)
                report.tp_value += tp_v
                report.fp_value += fp_v
                report.fn_value += fn_v
            else:
                # GT=no: tất cả pred_values đều là FP (LLM bịa value)
                fp_v = len(pred_values)
                report.fp_value += fp_v

            # ===== Per-query detail =====
            report.per_query.append({
                "query_id": pred.query_id,
                "gt_answer": gt_answer,
                "pred_answer": pred_answer,
                "stage1_correct": gt_answer == pred_answer,
                "gt_n_values": len(gt_values),
                "pred_n_values": len(pred_values),
                "tp_value": tp_v,
                "fp_value": fp_v,
                "fn_value": fn_v,
                "gt_values": json.dumps(gt_values, ensure_ascii=False),
                "pred_values": json.dumps(pred_values, ensure_ascii=False),
            })

        return report

    def export_csv(self, report: EvaluationReport):
        """Xuất 2 file CSV: summary và detail."""
        # Summary với 8 metrics
        rows = [
            # Stage 1
            {"Stage": "1 - Yes/No", "Metric": "Accuracy",
             "Numerator": report.tp + report.tn, "Denominator": report.total,
             "Percentage": f"{report.accuracy*100:.2f}%",
             "Paper_Source": "Murphy 2012 (ML)"},
            {"Stage": "1 - Yes/No", "Metric": "Precision",
             "Numerator": report.tp, "Denominator": report.tp + report.fp,
             "Percentage": f"{report.precision*100:.2f}%",
             "Paper_Source": "Manning 2008 (IR)"},
            {"Stage": "1 - Yes/No", "Metric": "Recall",
             "Numerator": report.tp, "Denominator": report.tp + report.fn,
             "Percentage": f"{report.recall*100:.2f}%",
             "Paper_Source": "Manning 2008 (IR)"},
            {"Stage": "1 - Yes/No", "Metric": "F1 Score",
             "Numerator": "-", "Denominator": "-",
             "Percentage": f"{report.f1*100:.2f}%",
             "Paper_Source": "Van Rijsbergen 1979"},
            # Stage 2
            {"Stage": "2 - Multi-Value", "Metric": "Value Precision",
             "Numerator": report.tp_value, "Denominator": report.tp_value + report.fp_value,
             "Percentage": f"{report.value_precision*100:.2f}%",
             "Paper_Source": "MUC-6 (1996), CoNLL-2003"},
            {"Stage": "2 - Multi-Value", "Metric": "Value Recall",
             "Numerator": report.tp_value, "Denominator": report.tp_value + report.fn_value,
             "Percentage": f"{report.value_recall*100:.2f}%",
             "Paper_Source": "MUC-6 (1996), CoNLL-2003"},
            {"Stage": "2 - Multi-Value", "Metric": "Value F1",
             "Numerator": "-", "Denominator": "-",
             "Percentage": f"{report.value_f1*100:.2f}%",
             "Paper_Source": "MUC-6 (1996)"},
            {"Stage": "2 - Multi-Value", "Metric": "AccDE (= Value Recall)",
             "Numerator": report.tp_value, "Denominator": report.tp_value + report.fn_value,
             "Percentage": f"{report.acc_de*100:.2f}%",
             "Paper_Source": "ESGReveal (Zou 2023)"},
            # Confusion matrix raw
            {"Stage": "Raw", "Metric": "Confusion: TP",
             "Numerator": report.tp, "Denominator": "-", "Percentage": "-", "Paper_Source": "-"},
            {"Stage": "Raw", "Metric": "Confusion: FP",
             "Numerator": report.fp, "Denominator": "-", "Percentage": "-", "Paper_Source": "-"},
            {"Stage": "Raw", "Metric": "Confusion: TN",
             "Numerator": report.tn, "Denominator": "-", "Percentage": "-", "Paper_Source": "-"},
            {"Stage": "Raw", "Metric": "Confusion: FN",
             "Numerator": report.fn, "Denominator": "-", "Percentage": "-", "Paper_Source": "-"},
        ]
        pd.DataFrame(rows).to_csv(Config.OUTPUT_EVAL_SUMMARY, index=False, encoding="utf-8-sig")
        logger.info(f"✅ Đã lưu {Config.OUTPUT_EVAL_SUMMARY}")

        # Detail per-query
        pd.DataFrame(report.per_query).to_csv(Config.OUTPUT_EVAL_DETAIL,
                                              index=False, encoding="utf-8-sig")
        logger.info(f"✅ Đã lưu {Config.OUTPUT_EVAL_DETAIL}")
