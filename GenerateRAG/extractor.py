"""
================================================================================
extractor.py - Stage 1 (Yes/No) + Stage 2 (MULTI-VALUE if Yes)
================================================================================
INPUT:
    1 query + danh sách top-K contexts (đã có sẵn từ input_data.json)

OUTPUT - SCHEMA MỚI HỖ TRỢ NHIỀU VALUES:
    PredictionRecord {
      query_id: "GRI 301-1",
      answer: "yes" | "no",
      values: [
        {"value": "7,5", "unit": "tỷ m³ khí", "year": null},
        {"value": "16.314.317", "unit": "kg malt", "year": "2023"},
        ...
      ],
      evidence: "câu chứng cứ tổng quan",
      reasoning: "lý do"
    }

KIẾN TRÚC:
    - Gọi Ollama qua HTTP API tại http://localhost:11434
    - Không cần API key, không rate limit
    - Mỗi query: gom top-K contexts → gửi LLM 1 lần
================================================================================
"""

import json
import time
import logging
import re
import requests
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any

from config import Config

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s')
logger = logging.getLogger(__name__)


# ==============================================================================
# DATA CLASSES
# ==============================================================================
@dataclass
class ValueItem:
    """Một cặp (value, unit, year) trong danh sách values."""
    value: str
    unit: Optional[str] = None
    year: Optional[str] = None

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class PredictionRecord:
    """Output của extractor cho 1 query."""
    query_id: str
    query: str
    answer: str  # "yes" or "no"
    values: List[Dict] = field(default_factory=list)  # List[{value, unit, year}]
    evidence: str = ""
    reasoning: str = ""
    raw_llm_output: str = ""
    model_used: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)


# ==============================================================================
# PROMPT TEMPLATES (Few-shot với MULTI-VALUE)
# ==============================================================================
SYSTEM_PROMPT = """Bạn là chuyên gia kiểm toán báo cáo phát triển bền vững theo chuẩn GRI.
Nhiệm vụ: phân tích các đoạn văn bản từ báo cáo doanh nghiệp và trả lời câu hỏi điều tra Yes/No.

QUY TẮC TUYỆT ĐỐI VỀ MULTI-VALUE:
1. Nếu answer="yes" và contexts có số liệu định lượng, BẮT BUỘC liệt kê TẤT CẢ số có đơn vị vào field "values".
2. Mỗi số là 1 object: {"value": "...", "unit": "...", "year": "..."}.
3. Nếu context có BẢNG với nhiều dòng × nhiều cột → trả về TẤT CẢ ô số (ví dụ 4 dòng × 2 năm = 8 values).
4. Nếu context có "X kg năm 2022, Y kg năm 2023" → trả về 2 values riêng biệt.
5. KHÔNG ĐƯỢC bịa số không có trong contexts. CHỈ trích số xuất hiện nguyên văn trong contexts.
6. KHÔNG ĐƯỢC trả về <3 values nếu contexts rõ ràng có 3+ số liên quan.

QUY TẮC OUTPUT:
- LUÔN trả về DUY NHẤT một JSON object hợp lệ.
- KHÔNG kèm văn bản giải thích bên ngoài.
- KHÔNG dùng markdown code fence."""

FEW_SHOT_EXAMPLES = """
VÍ DỤ 1 - Bảng nhiều dòng x nhiều năm (8 values):
Query: GRI 301-1 - Báo cáo có liệt kê tổng trọng lượng/thể tích nguyên liệu đầu vào không?
Contexts:
  #1 (GRI 301-1): "NVL chính Năm 2022 Năm 2023. Malt (kg) 16.314.317 14.619.640. Gạo (kg) 10.054.610 10.058.231. Đường (kg) 2.103.300 1.414.796. Hoa Hublon (kg) 24.293,85 22.864,8."

Output JSON:
{"answer":"yes","values":[{"value":"16.314.317","unit":"kg malt","year":"2022"},{"value":"14.619.640","unit":"kg malt","year":"2023"},{"value":"10.054.610","unit":"kg gạo","year":"2022"},{"value":"10.058.231","unit":"kg gạo","year":"2023"},{"value":"2.103.300","unit":"kg đường","year":"2022"},{"value":"1.414.796","unit":"kg đường","year":"2023"},{"value":"24.293,85","unit":"kg hoa Hublon","year":"2022"},{"value":"22.864,8","unit":"kg hoa Hublon","year":"2023"}],"evidence":"Bảng NVL chính: Malt, Gạo, Đường, Hoa Hublon - mỗi loại 2 năm 2022/2023.","reasoning":"Context chứa bảng 4 loại NVL x 2 năm = 8 ô số. Phải liệt kê đủ 8 values."}

VÍ DỤ 2 - Một số liệu duy nhất:
Query: GRI 305-1 - Báo cáo có công bố Scope 1 không?
Contexts:
  #1 (GRI 305-1): "Lượng phát thải Scope 1 năm 2023 đạt 17.24 tCO2e từ đốt nhiên liệu trực tiếp."
  #2 (GRI 305-2): "Scope 2: 543.21 tCO2e."

Output JSON:
{"answer":"yes","values":[{"value":"17.24","unit":"tCO2e","year":"2023"}],"evidence":"Lượng phát thải Scope 1 năm 2023 đạt 17.24 tCO2e.","reasoning":"Context #1 nhắc chính xác Scope 1 kèm số liệu."}

VÍ DỤ 3 - Yes nhưng không có số liệu:
Query: GRI 304-1 - Doanh nghiệp có hoạt động tại khu vực bảo tồn không?
Contexts:
  #1 (GRI 304-1): "Công ty cam kết bảo vệ đa dạng sinh học tại các khu vực hoạt động."

Output JSON:
{"answer":"yes","values":[],"evidence":"Công ty cam kết bảo vệ đa dạng sinh học.","reasoning":"Có nhắc nhưng không có số liệu định lượng."}

VÍ DỤ 4 - Không liên quan:
Query: GRI 305-3 - Doanh nghiệp có công bố Scope 3 không?
Contexts:
  #1 (GRI 305-1): "Doanh nghiệp đo lường Scope 1 và Scope 2."
  #2 (GRI 305-5): "Mục tiêu giảm phát thải 30% vào 2030."

Output JSON:
{"answer":"no","values":[],"evidence":"","reasoning":"Không context nào nhắc đến Scope 3 hoặc phát thải gián tiếp trong chuỗi cung ứng."}

VÍ DỤ 5 - Nhiều giá trị % với năm:
Query: GRI 302-3 - Báo cáo có chỉ số cường độ năng lượng không?
Contexts:
  #1 (GRI 302-3): "Bình quân điện kWh/sp: 1,42 (2019); 1,20 (2020); 1,18 (2021); 1,10 (2022); 0,21 (2023)."

Output JSON:
{"answer":"yes","values":[{"value":"1,42","unit":"kWh/sp","year":"2019"},{"value":"1,20","unit":"kWh/sp","year":"2020"},{"value":"1,18","unit":"kWh/sp","year":"2021"},{"value":"1,10","unit":"kWh/sp","year":"2022"},{"value":"0,21","unit":"kWh/sp","year":"2023"}],"evidence":"Bình quân điện kWh/sp qua 5 năm.","reasoning":"Liệt kê 5 values từ chuỗi 5 năm."}
"""


def reorder_contexts_u_shape(contexts: List[Dict]) -> List[Dict]:
    """
    Sắp xếp lại contexts theo hình chữ U để chống "Lost in the Middle" (Liu et al. 2023, NeurIPS).
    
    LLM nhớ tốt nhất ở ĐẦU và CUỐI prompt, kém nhất ở GIỮA.
    Chiến lược: contexts quan trọng → đầu + cuối; ít quan trọng → giữa.
    
    Ví dụ với 10 contexts (rank 1-10, rank thấp = quan trọng hơn):
        - Trước: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        - Sau (chữ U): [1, 3, 5, 7, 9, 10, 8, 6, 4, 2]
                       └─ Quan trọng nhất ở đầu ──┘  └─── Cuối ───┘
    
    Paper: Liu et al. (2023). "Lost in the Middle: How Language Models Use Long Contexts."
    arXiv:2307.03172
    """
    if not contexts or len(contexts) <= 2:
        return contexts
    
    # Sắp xếp theo rank tăng dần (rank 1 = quan trọng nhất)
    sorted_ctx = sorted(contexts, key=lambda c: c.get('rank', 999))
    
    # Tách thành 2 nhóm theo vị trí lẻ/chẵn (sau khi sort)
    # Lẻ (index 0, 2, 4...) → đầu prompt (giữ thứ tự)
    # Chẵn (index 1, 3, 5...) → cuối prompt (đảo ngược)
    head_part = sorted_ctx[::2]              # [rank 1, 3, 5, 7, 9]
    tail_part = sorted_ctx[1::2][::-1]       # [rank 10, 8, 6, 4, 2]
    
    return head_part + tail_part


def build_prompt(query_id: str, query: str, contexts: List[Dict]) -> str:
    # Áp dụng Context Reordering chữ U (chống Lost-in-the-Middle)
    reordered = reorder_contexts_u_shape(contexts)
    
    ctx_lines = []
    for i, c in enumerate(reordered, 1):
        ctx_lines.append(
            f"  [Vị trí {i}] (GRI={c['gri_code_retrieved']}): \"{c['text']}\""
        )
    contexts_str = "\n".join(ctx_lines)

    return f"""{FEW_SHOT_EXAMPLES}

---
BÂY GIỜ HÃY PHÂN TÍCH:

Query: {query_id} - {query}
Contexts (đã được sắp xếp ưu tiên theo hình chữ U - quan trọng nhất ở ĐẦU và CUỐI):
{contexts_str}

Trả lời DUY NHẤT một JSON object như các ví dụ trên (không markdown, không kèm gì khác).
NHỚ: Nếu có nhiều số liệu liên quan, liệt kê TẤT CẢ trong field "values" (dạng mảng).
"""


# ==============================================================================
# OLLAMA CLIENT
# ==============================================================================
class OllamaClient:
    """Client gọi Ollama qua HTTP API."""

    def __init__(self, base_url: str = Config.OLLAMA_BASE_URL,
                 model: str = Config.LLM_MODEL,
                 timeout: int = Config.OLLAMA_TIMEOUT):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def chat(self, system: str, user: str,
             temperature: float = Config.LLM_TEMPERATURE,
             max_tokens: int = Config.LLM_MAX_TOKENS) -> str:
        """Gọi Ollama /api/chat. Trả về raw text từ LLM."""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
            "format": "json",  # Ollama force JSON output
        }
        url = f"{self.base_url}/api/chat"
        resp = requests.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        return data.get("message", {}).get("content", "")


# ==============================================================================
# EXTRACTOR
# ==============================================================================
class GRIYesNoExtractor:
    """Extractor cho paradigm Yes/No + multi-value qua Ollama local."""

    def __init__(self, model: Optional[str] = None):
        self.model = model or Config.LLM_MODEL
        self.client = OllamaClient(model=self.model)
        logger.info(f"[Extractor] Ollama model: {self.model}")

    @staticmethod
    def _parse_json(raw: str) -> Dict:
        """
        Parse JSON từ LLM output. Xử lý các trường hợp:
          - JSON thuần
          - JSON trong markdown ```json ... ```
          - JSON sau text giải thích (GPT-OSS hay làm)
          - JSON có harmony format (GPT-OSS): <|channel|>...<|message|>{...}
          - Multiple JSON objects → lấy cái có "answer" field
        """
        if not raw:
            raise ValueError("Empty LLM output")

        raw = raw.strip()

        # 1. Xử lý harmony format của GPT-OSS (<|channel|>...)
        # Loại bỏ tất cả các thẻ <|...|>
        raw = re.sub(r'<\|[^|]*\|>', '', raw)

        # 2. Loại bỏ markdown code fence
        raw = re.sub(r'```(?:json)?\s*', '', raw)
        raw = re.sub(r'\s*```', '', raw)
        raw = raw.strip()

        # 3. Thử parse trực tiếp
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass

        # 4. Tìm TẤT CẢ các JSON object có thể có, lấy cái chứa field "answer"
        candidates = []
        depth = 0
        start = -1
        for i, ch in enumerate(raw):
            if ch == '{':
                if depth == 0:
                    start = i
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0 and start >= 0:
                    candidate_str = raw[start:i+1]
                    try:
                        obj = json.loads(candidate_str)
                        candidates.append(obj)
                    except json.JSONDecodeError:
                        pass
                    start = -1

        # 5. Ưu tiên candidate có field "answer"
        for obj in candidates:
            if isinstance(obj, dict) and "answer" in obj:
                return obj

        # 6. Nếu không có "answer", lấy candidate đầu tiên
        if candidates:
            return candidates[0]

        # 7. Last resort: thử parse sau khi clean control chars
        cleaned = re.sub(r'[\x00-\x1f\x7f]', '', raw)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            raise ValueError(f"Không parse được JSON. Raw output: {raw[:300]}")

    @staticmethod
    def _normalize_values(raw_values: Any) -> List[Dict]:
        """
        Chuẩn hóa field 'values' từ LLM output.
        Xử lý các trường hợp:
          - List of dicts (chuẩn): [{"value": ..., "unit": ..., "year": ...}]
          - List of strings (LLM lười): ["7.5 tỷ m³"]  → wrap thành dict
          - None hoặc [] → []
        """
        if not raw_values:
            return []
        if not isinstance(raw_values, list):
            return []

        normalized = []
        for item in raw_values:
            if isinstance(item, dict):
                normalized.append({
                    "value": str(item.get("value", "")).strip() if item.get("value") else "",
                    "unit": item.get("unit") or None,
                    "year": item.get("year") or None,
                })
            elif isinstance(item, str):
                # LLM trả về string thay vì dict → wrap
                normalized.append({"value": item.strip(), "unit": None, "year": None})
        # Lọc các item rỗng
        return [v for v in normalized if v["value"]]

    @staticmethod
    def _normalize_number_for_match(s: str) -> str:
        """
        Chuẩn hóa số để so khớp:
        - "16.314.317" → "16314317"
        - "1,42" → "142"  (chỉ bỏ phân tách hàng nghìn, không bỏ dấu thập phân)
        - "17.24" → "1724"
        Tóm lại: bỏ tất cả dấu chấm, phẩy, khoảng trắng → so theo chuỗi số thuần.
        """
        if not s:
            return ""
        return re.sub(r'[.,\s]', '', str(s).strip().lower())

    @classmethod
    def _verify_values_in_context(cls, values: List[Dict], contexts: List[Dict]) -> List[Dict]:
        """
        Verify TỪNG value có xuất hiện trong contexts gốc không.
        Theo paper ESGReveal: chống bịa value (hallucination).

        - Gom tất cả số trong contexts thành 1 tập (sau khi normalize)
        - Với mỗi value LLM trả, kiểm tra số (đã normalize) có trong tập đó không
        - Nếu KHÔNG → loại value đó (LLM bịa)
        """
        if not values:
            return values

        # Gom toàn bộ text từ contexts
        all_text = " ".join(
            c.get('text', '') if isinstance(c, dict) else str(c)
            for c in contexts
        )

        # Trích tất cả số (kèm dấu phẩy/chấm) từ contexts
        # Regex bắt cả số nguyên và số thập phân, có/không dấu phân tách
        number_pattern = re.compile(r'\d{1,3}(?:[.,]\d{3})*(?:[.,]\d+)?|\d+(?:[.,]\d+)?')
        all_numbers_in_context = set()
        for m in number_pattern.findall(all_text):
            normalized = cls._normalize_number_for_match(m)
            if normalized and len(normalized) >= 1:
                all_numbers_in_context.add(normalized)

        # Filter values: chỉ giữ lại nếu số sau normalize có trong tập trên
        verified = []
        for v in values:
            val_str = str(v.get('value', '')).strip()
            if not val_str:
                continue
            normalized_val = cls._normalize_number_for_match(val_str)
            # Kiểm tra normalized_val có là substring/match với 1 số nào trong context không
            if normalized_val in all_numbers_in_context:
                verified.append(v)
            else:
                # Thử match lỏng hơn: check substring
                found = False
                for ctx_num in all_numbers_in_context:
                    if normalized_val == ctx_num or normalized_val in ctx_num or ctx_num in normalized_val:
                        # Chỉ chấp nhận nếu độ dài chênh không quá 2 ký tự (tránh false match với số ngắn)
                        if abs(len(normalized_val) - len(ctx_num)) <= 1:
                            found = True
                            break
                if found:
                    verified.append(v)
                # else: LOẠI - đây là value bịa
        return verified

    def extract_one(self, query_id: str, query: str, contexts: List[Dict]) -> PredictionRecord:
        """Trích xuất cho 1 query - có verification chống bịa value."""
        user_prompt = build_prompt(query_id, query, contexts)
        raw_output = ""
        try:
            raw_output = self.client.chat(SYSTEM_PROMPT, user_prompt)
            data = self._parse_json(raw_output)

            # Bước 1: Parse + normalize
            values_raw = self._normalize_values(data.get("values", []))

            # Bước 2: Verify value có trong contexts gốc không (chống hallucination)
            values_verified = self._verify_values_in_context(values_raw, contexts)

            # Log nếu có value bị loại
            n_removed = len(values_raw) - len(values_verified)
            if n_removed > 0:
                logger.info(f"  ⚠️  Loại {n_removed} value bịa (không có trong contexts gốc)")

            return PredictionRecord(
                query_id=query_id,
                query=query,
                answer=str(data.get("answer", "no")).lower(),
                values=values_verified,
                evidence=str(data.get("evidence", "")),
                reasoning=str(data.get("reasoning", "")),
                raw_llm_output=raw_output[:1000],
                model_used=self.model,
            )
        except Exception as e:
            logger.error(f"Lỗi extract {query_id}: {e}")
            return PredictionRecord(
                query_id=query_id, query=query, answer="no",
                values=[], reasoning=f"ERROR: {str(e)[:200]}",
                raw_llm_output=raw_output[:500], model_used=self.model,
            )

    def extract_all(self, input_data: List[Dict]) -> List[PredictionRecord]:
        """Trích xuất cho toàn bộ list query."""
        results = []
        total = len(input_data)
        for i, item in enumerate(input_data, 1):
            t0 = time.time()
            logger.info(f"[{i}/{total}] {item['query_id']}")
            rec = self.extract_one(
                query_id=item['query_id'],
                query=item['query'],
                contexts=item['top_k_contexts'],
            )
            elapsed = time.time() - t0
            logger.info(f"  → answer={rec.answer}, n_values={len(rec.values)} ({elapsed:.1f}s)")
            results.append(rec)
            if Config.LLM_CALL_DELAY > 0:
                time.sleep(Config.LLM_CALL_DELAY)
        return results


if __name__ == "__main__":
    Config.validate()
    extractor = GRIYesNoExtractor()
    sample_contexts = [
        {"rank": 1, "gri_code_retrieved": "GRI 305-1", "score": -3.5,
         "text": "Phát thải Scope 1 năm 2023 đạt 17.24 tCO2e; Scope 2 là 543.21 tCO2e."},
    ]
    rec = extractor.extract_one(
        query_id="GRI 305-1",
        query="Báo cáo có công bố Scope 1 không?",
        contexts=sample_contexts,
    )
    print(json.dumps(rec.to_dict(), ensure_ascii=False, indent=2))
