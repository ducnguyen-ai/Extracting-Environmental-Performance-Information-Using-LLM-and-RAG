"""
================================================================================
reorder_logger.py - Xuất CSV log Context Reordering chữ U
================================================================================
Đọc input_data.json → áp dụng Reordering chữ U cho từng query
→ Xuất file CSV chi tiết thứ tự context trước/sau.

CỘT:
    query_id          - Mã GRI (vd GRI 301-1)
    position_in_prompt - Vị trí trong prompt sau reorder (1-10)
    original_rank     - Rank gốc theo retrieval score
    position_type     - Loại vị trí: ĐẦU / GIỮA / CUỐI prompt
    gri_code_retrieved - Mã GRI của context
    score             - Score retrieval gốc
    text_preview      - 200 ký tự đầu của context

PAPER: Liu et al. (2023). "Lost in the Middle: How LMs Use Long Contexts."
       arXiv:2307.03172

CÁCH DÙNG:
    python reorder_logger.py
    → Tạo file: reordering_log.csv
================================================================================
"""

import json
import logging
from typing import List, Dict

import pandas as pd

from config import Config
from extractor import reorder_contexts_u_shape

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s')
logger = logging.getLogger(__name__)


def classify_position(position: int, total: int) -> str:
    """Phân loại vị trí trong prompt: ĐẦU / GIỮA / CUỐI."""
    if position <= 2:
        return "🟢 ĐẦU prompt (LLM chú ý cao)"
    if position >= total - 1:
        return "🟢 CUỐI prompt (LLM chú ý cao)"
    return "🟡 GIỮA prompt (LLM dễ bỏ qua)"


def generate_reorder_log(input_path: str = Config.INPUT_JSON,
                          output_csv: str = "reordering_log.csv") -> pd.DataFrame:
    """
    Đọc input_data.json → reorder từng query → xuất CSV.
    """
    with open(input_path, 'r', encoding='utf-8') as f:
        input_data = json.load(f)

    rows = []
    for item in input_data:
        qid = item['query_id']
        original_contexts = item['top_k_contexts']
        reordered_contexts = reorder_contexts_u_shape(original_contexts)
        n = len(reordered_contexts)

        for position, ctx in enumerate(reordered_contexts, 1):
            text = ctx.get('text', '')
            rows.append({
                'query_id': qid,
                'position_in_prompt': position,
                'original_rank': ctx.get('rank', '?'),
                'position_type': classify_position(position, n),
                'gri_code_retrieved': ctx.get('gri_code_retrieved', '?'),
                'score': ctx.get('score', 0),
                'text_preview': text[:200] + ('...' if len(text) > 200 else ''),
            })

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    logger.info(f"✅ Đã xuất {len(df)} dòng → {output_csv}")
    logger.info(f"   ({len(input_data)} queries × {n} contexts/query)")

    return df


def generate_reorder_summary(input_path: str = Config.INPUT_JSON,
                              output_csv: str = "reordering_summary.csv") -> pd.DataFrame:
    """
    Xuất bản TÓM TẮT - mỗi query 1 dòng, thứ tự rank trước/sau dạng chuỗi.
    """
    with open(input_path, 'r', encoding='utf-8') as f:
        input_data = json.load(f)

    rows = []
    for item in input_data:
        qid = item['query_id']
        original = item['top_k_contexts']
        reordered = reorder_contexts_u_shape(original)

        original_ranks = [c.get('rank', '?') for c in original]
        reordered_ranks = [c.get('rank', '?') for c in reordered]

        rows.append({
            'query_id': qid,
            'n_contexts': len(original),
            'original_order': ' → '.join(f'#{r}' for r in original_ranks),
            'reordered_order_u_shape': ' → '.join(f'#{r}' for r in reordered_ranks),
            'head_ranks': str(reordered_ranks[:2]),
            'tail_ranks': str(reordered_ranks[-2:]),
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    logger.info(f"✅ Đã xuất tóm tắt {len(df)} queries → {output_csv}")
    return df


if __name__ == "__main__":
    print("="*72)
    print("📊 CONTEXT REORDERING LOG (Chữ U - Liu et al. 2023)")
    print("="*72)

    # Xuất bản chi tiết (mỗi context 1 dòng)
    df_detail = generate_reorder_log()
    print(f"\n[CHI TIẾT] {len(df_detail)} dòng → reordering_log.csv")

    # Xuất bản tóm tắt (mỗi query 1 dòng)
    df_summary = generate_reorder_summary()
    print(f"[TÓM TẮT]  {len(df_summary)} dòng → reordering_summary.csv")

    print("\n[PREVIEW TÓM TẮT - 5 dòng đầu]")
    print(df_summary.head(5).to_string(index=False))

    print("\n✅ Hoàn tất! Mở 2 file CSV để xem chi tiết.")
