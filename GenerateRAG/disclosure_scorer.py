"""
================================================================================
disclosure_scorer.py - DISCLOSURE LEVEL SCORING (Cormier & Magnan 2003)
================================================================================
Đo MỨC ĐỘ CÔNG BỐ THÔNG TIN (Disclosure Level) theo phương pháp chuẩn:

4 LEVELS (0-3) theo Cormier & Magnan (2003):
    Level 0 - No Disclosure     (0 điểm): Không công bố (answer=no)
    Level 1 - General           (1 điểm): Định tính chung (yes, không có value)
    Level 2 - Non-Quantitative  (2 điểm): Có value nhưng không có year
    Level 3 - Quantitative      (3 điểm): Có value + year đầy đủ

Disclosure Score = Tổng điểm / (3 × số queries)  → chuẩn hóa về [0, 1]

PAPER BACKING:
    - Cormier, D., & Magnan, M. (2003). "Environmental reporting management:
      A continental European perspective." Journal of Accounting and Public Policy, 22(1), 43-62.
      → Phương pháp gốc: 3 levels (quantitative=3, non-quantitative=2, general=1)
    - Liu, M. (2022). "Quantitative ESG disclosure and divergence of ESG ratings."
      Frontiers in Psychology, 13:936798.
      → Lý thuyết về tầm quan trọng của quantitative disclosure
================================================================================
"""

import json
import logging
from dataclasses import dataclass
from typing import Dict, List

import pandas as pd

from config import Config
from extractor import PredictionRecord

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s')
logger = logging.getLogger(__name__)


# ==============================================================================
# DISCLOSURE LEVEL DEFINITIONS (Cormier & Magnan 2003)
# ==============================================================================
LEVEL_NAMES = {
    0: "No Disclosure",
    1: "General",
    2: "Non-Quantitative",
    3: "Quantitative",
}

LEVEL_SCORES_RAW = {0: 0, 1: 1, 2: 2, 3: 3}
MAX_SCORE = 3  # Để chuẩn hóa về [0, 1]

LEVEL_COLORS = {
    0: "🔴", 1: "🟠", 2: "🟡", 3: "🟢",
}


def classify_disclosure_level(record: PredictionRecord) -> int:
    """
    Phân loại 1 record vào 1 trong 4 levels (0-3) theo Cormier & Magnan 2003.

    Logic:
        - answer="no"                            → Level 0 (No Disclosure)
        - answer="yes" + values=[]               → Level 1 (General)
        - answer="yes" + values nhưng KHÔNG year → Level 2 (Non-Quantitative)
        - answer="yes" + values + year           → Level 3 (Quantitative)
    """
    answer = str(record.answer).lower()

    if answer != "yes":
        return 0

    values = record.values or []

    if not values:
        return 1

    has_year = False
    for v in values:
        y = v.get('year')
        if y and str(y).strip() not in ("", "null", "None"):
            has_year = True
            break

    if has_year:
        return 3

    return 2


@dataclass
class DisclosureReport:
    """Báo cáo Disclosure Level theo Cormier & Magnan 2003."""
    per_query: List[Dict] = None
    level_counts: Dict[int, int] = None
    total_queries: int = 0

    def __post_init__(self):
        if self.per_query is None:
            self.per_query = []
        if self.level_counts is None:
            self.level_counts = {i: 0 for i in range(4)}  # 0, 1, 2, 3

    @property
    def overall_score(self) -> float:
        """Disclosure Score chuẩn hóa về [0, 1]."""
        if self.total_queries == 0:
            return 0.0
        total = sum(LEVEL_SCORES_RAW[lvl] * cnt for lvl, cnt in self.level_counts.items())
        return total / (MAX_SCORE * self.total_queries)

    @property
    def quantitative_ratio(self) -> float:
        """% queries đạt Level 3 (Quantitative)."""
        if self.total_queries == 0:
            return 0.0
        return self.level_counts[3] / self.total_queries

    def print_summary(self):
        print("\n" + "="*72)
        print("📊 DISCLOSURE LEVEL ANALYSIS (Cormier & Magnan 2003)")
        print("="*72)

        print(f"\n[Phân bố theo Level]")
        for lvl in range(4):
            cnt = self.level_counts[lvl]
            pct = cnt / self.total_queries * 100 if self.total_queries else 0
            bar = "█" * int(pct / 2)
            print(f"  {LEVEL_COLORS[lvl]} L{lvl} {LEVEL_NAMES[lvl]:<20} "
                  f"({LEVEL_SCORES_RAW[lvl]}đ): {cnt:>2} queries ({pct:5.1f}%) {bar}")

        print(f"\n[Tổng quan]")
        print(f"  Overall Disclosure Score: {self.overall_score:.4f} (chuẩn hóa [0-1])")
        print(f"  Quantitative Ratio (L3): {self.quantitative_ratio*100:.2f}%")
        print(f"  Tổng số queries: {self.total_queries}")

        print(f"\n[Paper Source]")
        print(f"  Cormier & Magnan (2003) - Journal of Accounting and Public Policy")
        print("="*72)


class DisclosureScorer:
    """Tính Disclosure Level theo Cormier & Magnan 2003."""

    def score(self, predictions: List[PredictionRecord]) -> DisclosureReport:
        report = DisclosureReport()
        report.total_queries = len(predictions)

        for pred in predictions:
            level = classify_disclosure_level(pred)
            report.level_counts[level] += 1

            years = set()
            for v in (pred.values or []):
                y = v.get('year')
                if y and str(y).strip() not in ("", "null", "None"):
                    years.add(str(y).strip())

            report.per_query.append({
                "query_id": pred.query_id,
                "answer": pred.answer,
                "n_values": len(pred.values or []),
                "n_years": len(years),
                "years": ", ".join(sorted(years)) if years else "-",
                "disclosure_level": level,
                "level_name": LEVEL_NAMES[level],
                "level_score": LEVEL_SCORES_RAW[level],
            })

        return report

    def export_csv(self, report: DisclosureReport, output_path: str):
        df = pd.DataFrame(report.per_query)
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        logger.info(f"✅ Đã lưu {output_path}")


def run_disclosure_scoring(predictions_path: str, output_csv: str = None):
    with open(predictions_path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    predictions = [PredictionRecord(**r) for r in raw]
    scorer = DisclosureScorer()
    report = scorer.score(predictions)
    report.print_summary()
    if output_csv:
        scorer.export_csv(report, output_csv)
    return report


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Cách dùng: python disclosure_scorer.py <predictions.json> [output.csv]")
        sys.exit(1)
    pred_path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else "disclosure_levels.csv"
    run_disclosure_scoring(pred_path, out_path)
