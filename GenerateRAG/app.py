"""
================================================================================
app.py - Streamlit App: GRI Environment Assistant + Evaluation Dashboard
================================================================================
TÍNH NĂNG:
    Tab 1: 💬 Trợ lý GRI - Người dùng đặt câu hỏi tự nhiên, nhận câu trả lời
    Tab 2: 🔬 Thử nghiệm 22 query mẫu - Test trực tiếp với input_data.json
    Tab 3: 📊 Dashboard so sánh - So sánh kết quả 3 LLM (cần chạy compare.py trước)

CÁCH CHẠY:
    pip install streamlit plotly requestsx`
    streamlit run app.py

YÊU CẦU:
    - Ollama đang chạy ở localhost:11434
    - Đã pull ít nhất 1 model: llama3.1:8b / mistral:7b / qwen2.5:7b
================================================================================
"""

import json
import os
import glob
import time
import re
from pathlib import Path

import requests
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# ==============================================================================
# CẤU HÌNH
# ==============================================================================
st.set_page_config(
    page_title="GRI Environment Assistant",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

OLLAMA_URL = "http://localhost:11434"

AVAILABLE_MODELS = {
    "qwen2.5:7b":   "🐼 Qwen 2.5 7B"
}

# CSS
st.markdown("""
<style>
    .main-header { font-size: 2rem; font-weight: 700; color: #1e3a8a; margin-bottom: 0.5rem; }
    .answer-yes { background: linear-gradient(135deg, #10b981 0%, #059669 100%); color: white;
                  padding: 1rem; border-radius: 10px; font-size: 1.3rem; font-weight: 600; }
    .answer-no  { background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%); color: white;
                  padding: 1rem; border-radius: 10px; font-size: 1.3rem; font-weight: 600; }
    .value-card { background: #f3f4f6; padding: 0.7rem; border-radius: 8px; margin: 0.3rem 0;
                  border-left: 4px solid #3b82f6; }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# HELPERS
# ==============================================================================
def check_ollama_status(model_name):
    """Check Ollama running + model exists."""
    try:
        resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        models = [m['name'] for m in resp.json().get('models', [])]
        return True, any(model_name in m for m in models), models
    except Exception:
        return False, False, []


def call_ollama(model: str, system: str, user: str,
                temperature: float = 0.0, max_tokens: int = 800) -> str:
    """Gọi Ollama qua HTTP."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
        "format": "json",
    }
    resp = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=300)
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


def parse_llm_json(raw: str) -> dict:
    """Parse JSON từ output LLM (xử lý nhiều case bất thường)."""
    if not raw:
        raise ValueError("Empty LLM output")
    raw = raw.strip()
    # Remove harmony tags & markdown
    raw = re.sub(r'<\|[^|]*\|>', '', raw)
    raw = re.sub(r'```(?:json)?\s*', '', raw)
    raw = re.sub(r'\s*```', '', raw)
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Tìm JSON object có field "answer"
    candidates = []
    depth, start = 0, -1
    for i, ch in enumerate(raw):
        if ch == '{':
            if depth == 0:
                start = i
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0 and start >= 0:
                try:
                    candidates.append(json.loads(raw[start:i+1]))
                except json.JSONDecodeError:
                    pass
                start = -1
    for obj in candidates:
        if isinstance(obj, dict) and "answer" in obj:
            return obj
    if candidates:
        return candidates[0]
    raise ValueError(f"Không parse được JSON: {raw[:200]}")


# ==============================================================================
# PROMPT TEMPLATES
# ==============================================================================
SYSTEM_PROMPT_EXTRACT = """Bạn là chuyên gia kiểm toán báo cáo phát triển bền vững theo chuẩn GRI.
Phân tích các đoạn văn bản và trả lời câu hỏi điều tra Yes/No.
Nếu Yes, trích xuất TẤT CẢ số liệu định lượng liên quan.
LUÔN trả về DUY NHẤT một JSON object, không kèm văn bản giải thích bên ngoài."""

FEW_SHOT = """
VÍ DỤ 1 (BẢNG nhiều loại × nhiều năm - PHẢI trả ĐỦ tất cả):
Query: GRI 301-1 - Báo cáo có liệt kê nguyên liệu đầu vào không?
Contexts:
  #1: "Malt (kg) 16.314.317 (2022) 14.619.640 (2023). Gạo (kg) 10.054.610 (2022) 10.058.231 (2023)."

Output:
{"answer":"yes","values":[{"value":"16.314.317","unit":"kg malt","year":"2022"},{"value":"14.619.640","unit":"kg malt","year":"2023"},{"value":"10.054.610","unit":"kg gạo","year":"2022"},{"value":"10.058.231","unit":"kg gạo","year":"2023"}],"evidence":"Bảng NVL có 2 loại × 2 năm = 4 values.","reasoning":"Phải liệt kê đủ 4 values, không gộp."}

VÍ DỤ 2 (đơn giản, 2 năm):
Query: GRI 305-1 - Báo cáo có công bố Scope 1 không?
Contexts:
  #1: "Phát thải Scope 1 năm 2023 đạt 17.24 tCO2e; năm 2022 là 18.5 tCO2e."

Output:
{"answer":"yes","values":[{"value":"17.24","unit":"tCO2e Scope 1","year":"2023"},{"value":"18.5","unit":"tCO2e Scope 1","year":"2022"}],"evidence":"...","reasoning":"..."}

VÍ DỤ 3 (yes nhưng không có số):
Query: GRI 304-1 - Doanh nghiệp có hoạt động tại khu vực bảo tồn không?
Contexts:
  #1: "Công ty cam kết bảo vệ đa dạng sinh học."

Output:
{"answer":"yes","values":[],"evidence":"...","reasoning":"Có nhắc nhưng không có số."}

VÍ DỤ 4 (no):
Query: GRI 305-3 - Doanh nghiệp có công bố Scope 3 không?
Contexts:
  #1: "Doanh nghiệp đo lường Scope 1 và Scope 2."

Output:
{"answer":"no","values":[],"evidence":"","reasoning":"Không context nào nhắc Scope 3."}
"""


def extract_year_from_question(user_input: str) -> list:
    """
    Phát hiện năm user hỏi trong câu hỏi.
    Trả về list năm, hoặc [] nếu không có (hỏi chung).

    Ví dụ:
        "phát thải năm 2022 là bao nhiêu" → ["2022"]
        "so sánh 2022 và 2023" → ["2022", "2023"]
        "báo cáo có công bố không" → []
    """
    years = re.findall(r'\b(20[0-2]\d)\b', user_input)
    return sorted(set(years))


def reorder_contexts_u_shape(contexts: list) -> list:
    """
    Sắp xếp contexts theo hình chữ U (Liu et al. 2023 - Lost in the Middle).
    Quan trọng nhất → đầu prompt + cuối prompt; ít quan trọng → giữa.

    Example: 10 contexts [rank 1..10] → output [1,3,5,7,9, 10,8,6,4,2]
    """
    if not contexts or len(contexts) <= 2:
        return list(contexts)

    sorted_ctx = sorted(contexts, key=lambda c: c.get('rank', 999))
    head_part = sorted_ctx[::2]              # [rank 1, 3, 5, 7, 9]
    tail_part = sorted_ctx[1::2][::-1]       # [rank 10, 8, 6, 4, 2]
    return head_part + tail_part


def build_extraction_prompt(query: str, contexts: list, target_years: list = None) -> str:
    """
    Build prompt cho extraction.
    Áp dụng Context Reordering chữ U trước khi build prompt (Liu et al. 2023).
    target_years: list năm user yêu cầu (vd ["2022"]) hoặc [] = hỏi chung.
    """
    # Áp dụng Context Reordering chữ U (chống Lost-in-the-Middle)
    reordered = reorder_contexts_u_shape(contexts)

    ctx_lines = []
    for i, c in enumerate(reordered, 1):
        if isinstance(c, dict):
            ctx_lines.append(f"  [Vị trí {i}] (GRI={c.get('gri_code_retrieved','?')}): \"{c.get('text', str(c))}\"")
        else:
            ctx_lines.append(f"  [Vị trí {i}]: \"{c}\"")
    contexts_str = "\n".join(ctx_lines)

    # Build instruction về năm
    if target_years:
        years_str = ", ".join(target_years)
        if len(target_years) == 1:
            year_instruction = f"""

⚠️ QUAN TRỌNG: Người dùng đang hỏi cụ thể về NĂM {years_str}.
- CHỈ trích các value thuộc năm {years_str}, BỎ QUA value các năm khác.
- Mỗi value PHẢI có field "year" = "{years_str}".
- Nếu context có data nhiều năm, CHỈ lấy năm {years_str}.
- Field "unit" PHẢI ghi RÕ loại nguyên liệu/chỉ số (ví dụ: "kg malt", "kg gạo", "kWh điện năng"), KHÔNG ghi chỉ "kg" hoặc "kWh"."""
        else:
            year_instruction = f"""

⚠️ QUAN TRỌNG: Người dùng đang hỏi về NHIỀU NĂM: {years_str}.
- BẮT BUỘC trích value của TẤT CẢ {len(target_years)} năm: {years_str}.
- Ví dụ: nếu context có malt 2022 và malt 2023 → PHẢI trả VỀ CẢ 2 VALUES (1 cho 2022, 1 cho 2023).
- Mỗi value field "year" phải là 1 trong: {years_str}.
- BỎ QUA value của các năm khác ngoài {years_str}.
- Field "unit" PHẢI ghi RÕ loại (ví dụ: "kg malt", "kg gạo"), KHÔNG ghi chỉ "kg"."""
    else:
        year_instruction = """

⚠️ Người dùng hỏi CHUNG (không chỉ định năm cụ thể).
- LIỆT KÊ TẤT CẢ value của TẤT CẢ các năm có trong contexts.
- Nếu context có data nhiều năm (vd 2022 + 2023), trả về CẢ HAI năm.
- Mỗi loại nguyên liệu × mỗi năm = 1 value RIÊNG (vd: malt 2022 + malt 2023 = 2 values).
- KHÔNG bỏ sót năm nào.
- Field "unit" PHẢI ghi RÕ loại (ví dụ: "kg malt", "kg gạo", "kWh điện năng")."""

    return f"""{FEW_SHOT}

---
BÂY GIỜ HÃY PHÂN TÍCH:

Query: {query}
Contexts:
{contexts_str}
{year_instruction}

Trả lời JSON theo schema như ví dụ.
"""


# ==============================================================================
# RENDER ANSWER (đẹp, thân thiện cho user)
# ==============================================================================
def render_answer(result: dict, elapsed: float = None, contexts: list = None):
    """Hiển thị câu trả lời dạng người dùng-thân thiện.
    
    contexts: list các đoạn báo cáo gốc (nếu có) → hiển thị làm evidence
    """
    answer = str(result.get('answer', 'no')).lower()
    values = result.get('values', []) or []
    reasoning = result.get('reasoning', '')

    # Câu trả lời chính (dạng text tự nhiên)
    if answer == 'yes':
        if values:
            value_list = []
            for v in values:
                txt = str(v.get('value', '?'))
                if v.get('unit'):
                    txt += f" {v['unit']}"
                if v.get('year'):
                    txt += f" (năm {v['year']})"
                value_list.append(txt)
            natural_answer = f"✅ <strong>CÓ</strong> — Báo cáo có công bố thông tin này. Các số liệu cụ thể: {', '.join(value_list)}."
        else:
            natural_answer = "✅ <strong>CÓ</strong> — Báo cáo có đề cập đến thông tin này (định tính, không có số liệu cụ thể)."
        st.markdown(f'<div class="answer-yes">{natural_answer}</div>', unsafe_allow_html=True)
    else:
        natural_answer = "❌ <strong>KHÔNG</strong> — Báo cáo không công bố thông tin này trong các đoạn văn bản đã cho."
        st.markdown(f'<div class="answer-no">{natural_answer}</div>', unsafe_allow_html=True)

    if elapsed:
        st.caption(f"⏱️ Thời gian xử lý: {elapsed:.1f}s")

    # Chi tiết
    if values:
        st.markdown("##### 📊 Chi tiết số liệu trích xuất")
        df_v = pd.DataFrame(values)
        st.dataframe(df_v, use_container_width=True, hide_index=True)

    # Evidence từ contexts gốc (nguồn dữ liệu thực)
    if contexts:
        # Lấy danh sách value để highlight trong câu
        value_strings = [str(v.get('value', '')) for v in values if v.get('value')]

        # Helper: normalize số để match lỏng (16.314.317 = 16,314,317 = 16314317)
        def normalize_num(s):
            return re.sub(r'[.,\s]', '', str(s))

        # Chỉ hiển thị câu CHỨA ít nhất 1 value (relaxed matching)
        evidence_contexts = []
        for c in contexts:
            text = c.get('text', '') if isinstance(c, dict) else str(c)
            text_normalized = normalize_num(text)

            if value_strings:
                # Match lỏng: so sánh sau khi normalize cả 2 bên
                found_match = False
                for v in value_strings:
                    if not v:
                        continue
                    v_norm = normalize_num(v)
                    if v_norm and v_norm in text_normalized:
                        found_match = True
                        break
                if found_match:
                    evidence_contexts.append((c, True))
            else:
                # Không có value → hiển thị tất cả nếu answer=yes
                if answer == 'yes':
                    evidence_contexts.append((c, False))

        if evidence_contexts:
            # Hiển thị TỐI ĐA 10 câu thay vì 5 (đảm bảo cover nhiều values)
            display_count = min(len(evidence_contexts), 10)
            with st.expander(f"📝 Câu chứng cứ từ báo cáo gốc ({len(evidence_contexts)} câu)", expanded=True):
                for ctx, has_value in evidence_contexts[:display_count]:
                    text = ctx.get('text', '') if isinstance(ctx, dict) else str(ctx)
                    gri = ctx.get('gri_code_retrieved', 'N/A') if isinstance(ctx, dict) else ''

                    # Highlight các value trong câu (cả original và normalized form)
                    highlighted = text
                    for v in sorted(value_strings, key=len, reverse=True):
                        if not v:
                            continue
                        # Highlight nguyên bản trước
                        if v in highlighted:
                            highlighted = highlighted.replace(
                                v,
                                f'<mark style="background-color: #fef08a; color: #000; padding: 2px 4px; border-radius: 3px; font-weight: bold;">{v}</mark>'
                            )

                    icon = "✅" if has_value else "📄"
                    st.markdown(f"{icon} **[{gri}]** {highlighted}", unsafe_allow_html=True)
                    st.markdown("---")
        elif answer == 'no':
            # Khi answer=no, hiển thị toàn bộ contexts đã xem qua
            with st.expander(f"📄 AI đã xem qua {len(contexts)} đoạn văn bản nhưng không tìm thấy thông tin liên quan"):
                for ctx in contexts[:5]:
                    text = ctx.get('text', '') if isinstance(ctx, dict) else str(ctx)
                    gri = ctx.get('gri_code_retrieved', 'N/A') if isinstance(ctx, dict) else ''
                    st.markdown(f"**[{gri}]** {text[:300]}{'...' if len(text) > 300 else ''}")
                    st.markdown("---")

    if reasoning:
        with st.expander("🧠 Lý do suy luận của AI"):
            st.write(reasoning)


# ==============================================================================
# SIDEBAR - Chọn model
# ==============================================================================
with st.sidebar:
    st.markdown("### 🤖 Chọn LLM")
    selected_model = st.selectbox(
        "Model:",
        list(AVAILABLE_MODELS.keys()),
        format_func=lambda x: AVAILABLE_MODELS[x],
        index=0,
    )

    # Check status
    ollama_ok, model_ok, available = check_ollama_status(selected_model)

    if not ollama_ok:
        st.error("❌ Ollama chưa chạy")
        st.code("Khởi động Ollama:\nollama serve", language="bash")
    elif not model_ok:
        st.warning(f"⚠️ Model `{selected_model}` chưa pull")
        st.code(f"ollama pull {selected_model}", language="bash")
    else:
        st.success(f"✅ Sẵn sàng: {selected_model}")

    st.markdown("---")
    st.markdown("### 📚 21 mã GRI hỗ trợ")
    with st.expander("Xem danh sách"):
        gri_list = [
            "GRI 301-1, 301-2, 301-3: Nguyên vật liệu",
            "GRI 302-1, 302-3, 302-4: Năng lượng",
            "GRI 303-3, 303-4, 303-5: Nước & nước thải",
            "GRI 304-1, 304-4: Đa dạng sinh học",
            "GRI 305-1 → 305-7: Phát thải KNK",
            "GRI 306-3, 306-4, 306-5: Chất thải",
            "GRI 307-1: Tuân thủ pháp luật",
            "GRI 308-1: Đánh giá nhà cung cấp",
        ]
        for g in gri_list:
            st.write(f"• {g}")


# ==============================================================================
# HEADER
# ==============================================================================
st.markdown('<div class="main-header">🌱 GRI Environment Assistant</div>',
            unsafe_allow_html=True)
st.caption("Sử dụng LLM để phân tích báo cáo doanh nghiệp theo chuẩn GRI")


# ==============================================================================
# TABS
# ==============================================================================
tab1, tab3, tab4, tab5 = st.tabs([
    "💬 Đặt câu hỏi",
    "📊 So sánh metrics (Stage 1+2)",
    "📈 Disclosure Level (Phase 2)",
    "🎯 RAGAS - Generation Quality (Phase 3)",
])


# ==============================================================================
# TAB 1: HỎI TỰ NHIÊN — AI TỰ TÌM TRONG DỮ LIỆU BÁO CÁO
# ==============================================================================
def find_best_query(user_input: str, queries_data: list) -> tuple:
    """
    Match câu hỏi của user với 1 trong 22 query có sẵn bằng keyword overlap.
    Trả về (matched_item, score, all_scores).
    """
    user_lower = user_input.lower()

    # Stop words tiếng Việt
    stop_words = {'có', 'không', 'và', 'hoặc', 'của', 'cho', 'là', 'được', 'trong',
                  'báo', 'cáo', 'doanh', 'nghiệp', 'về', 'các', 'theo', 'từ', 'tại',
                  'bằng', 'để', 'này', 'kia', 'gì', 'như', 'thế', 'nào', 'một', 'những',
                  'mà', 'với', 'do', 'tới', 'đến', 'sẽ', 'phải', 'thì', 'nếu', 'khi'}

    def tokenize(text):
        text = re.sub(r'[^\w\s%]', ' ', text.lower())
        words = text.split()
        # Giữ lại từ có ý nghĩa (>2 ký tự, không phải stop word) + số/đơn vị quan trọng
        return set(w for w in words if len(w) > 2 and w not in stop_words)

    # Thêm các từ khóa mạnh được boost
    boost_keywords = {
        'scope': 3, 'co2': 3, 'tco2e': 3, 'kwh': 2, 'gj': 2, 'mj': 2,
        'phát thải': 3, 'năng lượng': 2, 'nước': 2, 'chất thải': 2,
        'nguyên liệu': 2, 'tái chế': 2, 'tái sử dụng': 2, 'bảo tồn': 2,
        'đa dạng sinh học': 3, 'vi phạm': 2, 'tuân thủ': 2, 'pháp luật': 2,
        'cường độ': 3, 'tiết kiệm': 2, 'sáng kiến': 2, 'nhà cung cấp': 3,
        'thu hồi': 2, 'tiêu thụ': 2, 'xả thải': 3, 'gri': 5,
    }

    user_tokens = tokenize(user_input)

    scores = []
    for item in queries_data:
        full_text = (item.get('query_id', '') + ' ' + item.get('query', '')).lower()
        item_tokens = tokenize(full_text)

        # Cơ bản: số từ trùng nhau / số từ user
        overlap = user_tokens & item_tokens
        score = len(overlap) / max(len(user_tokens), 1) * 10

        # Bonus cho từ khóa quan trọng có trong cả user query và item
        for kw, weight in boost_keywords.items():
            if kw in user_lower and kw in full_text:
                score += weight

        # Match trực tiếp GRI code
        gri_match = re.search(r'gri\s*(\d{3})[\s\-]*(\d+)?', user_lower)
        if gri_match:
            user_gri = f"gri {gri_match.group(1)}"
            if gri_match.group(2):
                user_gri += f"-{gri_match.group(2)}"
            if user_gri in full_text:
                score += 20

        scores.append((item, score))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[0][0], scores[0][1], scores


with tab1:
    st.markdown("### 💬 Đặt câu hỏi về báo cáo phát triển bền vững")
    st.caption("Gõ câu hỏi tự nhiên về thông tin GRI bạn muốn kiểm tra — AI sẽ phân tích báo cáo doanh nghiệp Việt Nam và trả lời")

    # Load data
    if not os.path.exists("input_data.json"):
        st.error("❌ Thiếu file `input_data.json` — đặt vào cùng folder với app.py")
        st.stop()

    with open("input_data.json", "r", encoding="utf-8") as f:
        all_queries = json.load(f)

    # Ô input đơn giản như chat
    user_question = st.text_area(
        "Câu hỏi của bạn:",
        placeholder="Ví dụ:\n• Báo cáo có công bố lượng phát thải Scope 1 không?\n• Doanh nghiệp có tiết kiệm năng lượng không?\n• Có bị phạt vi phạm môi trường không?",
        height=100,
        key="chat_question",
    )

    # Nút phân tích
    if st.button("🚀 Phân tích", type="primary", use_container_width=True):
        if not ollama_ok or not model_ok:
            st.error("⚠️ Ollama chưa sẵn sàng. Xem hướng dẫn ở sidebar.")
        elif not user_question.strip():
            st.warning("⚠️ Vui lòng nhập câu hỏi")
        else:
            # Bước 1: Match với 22 query
            with st.spinner("🔍 Đang tìm thông tin liên quan trong báo cáo..."):
                matched_item, score, all_scores = find_best_query(user_question, all_queries)

            if score < 3:
                st.warning(f"⚠️ Câu hỏi của bạn không khớp với mã GRI nào trong dữ liệu. "
                          f"Hãy thử các câu hỏi liên quan đến môi trường, năng lượng, nước, "
                          f"phát thải, chất thải, nhà cung cấp...")
                st.stop()

            # Bước 1.5: Phát hiện năm user yêu cầu
            target_years = extract_year_from_question(user_question)

            # Hiển thị mã GRI đã match + năm (nếu có)
            year_info = f" — lọc theo năm **{', '.join(target_years)}**" if target_years else " — hỏi **chung mọi năm**"
            st.success(f"📌 Câu hỏi của bạn liên quan đến **{matched_item['query_id']}** "
                      f"(độ khớp: {score:.1f}){year_info}")

            with st.expander(f"📄 AI sẽ phân tích dựa trên {len(matched_item['top_k_contexts'])} đoạn văn bản từ báo cáo"):
                for c in matched_item['top_k_contexts'][:5]:
                    st.caption(f"• {c['text'][:200]}{'...' if len(c['text']) > 200 else ''}")
                if len(matched_item['top_k_contexts']) > 5:
                    st.caption(f"... và {len(matched_item['top_k_contexts']) - 5} đoạn khác")

            # ===== Hiển thị Context Reordering chữ U (chống Lost-in-the-Middle) =====
            original_ctx = matched_item['top_k_contexts']
            reordered_ctx = reorder_contexts_u_shape(original_ctx)

            with st.expander("🔄 Context Reordering chữ U (Liu et al. 2023)", expanded=False):
                st.caption("LLM nhớ tốt nhất ở **ĐẦU** và **CUỐI** prompt, kém nhất ở **GIỮA**. "
                          "Hệ thống sắp xếp lại để contexts quan trọng nằm ở 2 đầu.")

                col_left, col_right = st.columns(2)

                with col_left:
                    st.markdown("##### 📋 Thứ tự GỐC (theo retrieval score)")
                    original_ranks = [c.get('rank', '?') for c in original_ctx]
                    st.code(" → ".join([f"#{r}" for r in original_ranks]), language=None)
                    for i, c in enumerate(original_ctx, 1):
                        rank = c.get('rank', '?')
                        gri = c.get('gri_code_retrieved', '?')
                        text_preview = c.get('text', '')[:80]
                        st.markdown(f"**Vị trí {i}** — Rank #{rank} `[{gri}]`")
                        st.caption(f"{text_preview}{'...' if len(c.get('text','')) > 80 else ''}")

                with col_right:
                    st.markdown("##### 🎯 Thứ tự SAU REORDERING (chữ U)")
                    reordered_ranks = [c.get('rank', '?') for c in reordered_ctx]
                    st.code(" → ".join([f"#{r}" for r in reordered_ranks]), language=None)

                    n = len(reordered_ctx)
                    head_end = (n + 1) // 2  # nửa đầu

                    for i, c in enumerate(reordered_ctx, 1):
                        rank = c.get('rank', '?')
                        gri = c.get('gri_code_retrieved', '?')
                        text_preview = c.get('text', '')[:80]

                        # Đánh dấu vị trí: đầu / giữa / cuối
                        if i <= 2:
                            position_tag = "🟢 **ĐẦU prompt** (LLM chú ý cao)"
                        elif i >= n - 1:
                            position_tag = "🟢 **CUỐI prompt** (LLM chú ý cao)"
                        else:
                            position_tag = "🟡 Giữa prompt (LLM dễ bỏ qua)"

                        st.markdown(f"**Vị trí {i}** — Rank #{rank} `[{gri}]` — {position_tag}")
                        st.caption(f"{text_preview}{'...' if len(c.get('text','')) > 80 else ''}")

                # Sơ đồ trực quan
                st.markdown("---")
                st.markdown("##### 📊 Sơ đồ trực quan")
                viz_data = []
                for i, c in enumerate(reordered_ctx, 1):
                    rank = c.get('rank', 0)
                    # Score quan trọng: rank thấp = quan trọng cao
                    importance = 11 - rank if isinstance(rank, int) else 5
                    viz_data.append({
                        "Vị trí trong prompt": f"#{i}",
                        "Rank gốc": f"Rank {rank}",
                        "Độ quan trọng": importance,
                    })
                df_viz = pd.DataFrame(viz_data)
                fig_reorder = px.bar(
                    df_viz, x="Vị trí trong prompt", y="Độ quan trọng",
                    text="Rank gốc",
                    color="Độ quan trọng",
                    color_continuous_scale="RdYlGn",
                    height=300,
                )
                fig_reorder.update_traces(textposition='outside')
                fig_reorder.update_layout(
                    yaxis_title="Độ quan trọng (rank ngược)",
                    showlegend=False,
                    title="Thứ tự sau Reordering — Quan trọng ở 2 đầu (chữ U)",
                )
                st.plotly_chart(fig_reorder, use_container_width=True)
                st.caption("📚 **Paper:** Liu et al. (2023). *Lost in the Middle: "
                          "How Language Models Use Long Contexts*. arXiv:2307.03172")

            # Bước 2: Gọi LLM (kèm thông tin năm)
            with st.spinner(f"🤖 {selected_model} đang phân tích..."):
                prompt = build_extraction_prompt(
                    f"{matched_item['query_id']} - {matched_item['query']}",
                    matched_item['top_k_contexts'],
                    target_years=target_years,
                )
                t0 = time.time()
                try:
                    raw = call_ollama(selected_model, SYSTEM_PROMPT_EXTRACT, prompt)
                    elapsed = time.time() - t0
                    result = parse_llm_json(raw)

                    # Bước 3: Filter post-LLM theo target_years (đề phòng LLM bỏ qua hint)
                    if target_years and result.get('values'):
                        filtered_values = [
                            v for v in result['values']
                            if str(v.get('year', '')).strip() in target_years
                        ]
                        n_removed = len(result['values']) - len(filtered_values)
                        if n_removed > 0:
                            st.info(f"ℹ️ Đã lọc bỏ {n_removed} value không thuộc năm {', '.join(target_years)} "
                                   f"(LLM trả thừa, system đã tự lọc lại).")
                        result['values'] = filtered_values

                    st.markdown("---")
                    st.markdown("### 💡 Câu trả lời")
                    render_answer(result, elapsed=elapsed, contexts=matched_item['top_k_contexts'])
                except Exception as e:
                    st.error(f"❌ Lỗi: {e}")
                    with st.expander("Debug"):
                        st.code(raw if 'raw' in locals() else "(no output)")


# ==============================================================================
# TAB 2: DASHBOARD SO SÁNH 3 LLM
# ==============================================================================
with tab3:
    st.markdown("### 📊 Dashboard so sánh 3 LLM")
    st.caption("Kết quả từ chạy `python compare.py` — cần có sẵn file `evaluation_summary__*.csv`")

    # Tìm file kết quả
    summary_files = sorted(glob.glob("evaluation_summary__*.csv"))

    if not summary_files:
        st.warning("⚠️ Chưa có kết quả benchmark. Chạy lệnh sau trước:")
        st.code("python compare.py", language="bash")
    else:
        # Load và gộp
        summary_data = []
        for f in summary_files:
            tag = Path(f).stem.replace("evaluation_summary__", "")
            df = pd.read_csv(f)
            df['Percentage_num'] = (
                df['Percentage'].astype(str).str.rstrip('%')
                  .replace('-', '0').astype(float)
            )
            row = {"Model": tag}
            for _, r in df.iterrows():
                row[r['Metric']] = r['Percentage_num']
            summary_data.append(row)

        df_summary = pd.DataFrame(summary_data)

        # Bảng so sánh
        st.markdown("#### Bảng so sánh metrics chính")
        main_cols = ["Model", "Accuracy", "Precision", "Recall", "F1 Score"]
        available = [c for c in main_cols if c in df_summary.columns]
        st.dataframe(
            df_summary[available].style.format({c: "{:.2f}%" for c in available if c != "Model"}),
            use_container_width=True, hide_index=True,
        )

        # Bar chart
        st.markdown("#### Biểu đồ so sánh")
        chart_cols = [c for c in available if c != "Model"]
        df_long = df_summary[["Model"] + chart_cols].melt(
            id_vars=["Model"], var_name="Metric", value_name="Score"
        )
        fig = px.bar(
            df_long, x="Metric", y="Score", color="Model", barmode="group",
            text=df_long["Score"].apply(lambda x: f"{x:.1f}%"),
            color_discrete_sequence=px.colors.qualitative.Set2, height=450,
        )
        fig.update_traces(textposition='outside')
        fig.update_layout(yaxis_title="Điểm (%)", yaxis_range=[0, 105])
        st.plotly_chart(fig, use_container_width=True)

        # Best model badges
        st.markdown("#### 🏆 Model dẫn đầu")
        cols = st.columns(len(chart_cols))
        for i, metric in enumerate(chart_cols):
            with cols[i]:
                best_idx = df_summary[metric].idxmax()
                st.metric(
                    label=metric,
                    value=f"{df_summary.loc[best_idx, metric]:.2f}%",
                    delta=f"🏆 {df_summary.loc[best_idx, 'Model']}",
                )


# ==============================================================================
# TAB 4: DISCLOSURE LEVEL (Phase 2)
# ==============================================================================
with tab4:
    st.markdown("### 📈 Disclosure Level Analysis")
    st.caption("Phân tích MỨC ĐỘ CÔNG BỐ thông tin theo phương pháp Cormier & Magnan (2003) — kết quả từ `python compare.py`")

    disclosure_files = sorted(glob.glob("disclosure__*.csv"))
    if not disclosure_files:
        st.warning("⚠️ Chưa có file `disclosure__*.csv`. Chạy `python compare.py` trước.")
    else:
        # Định nghĩa levels (Cormier & Magnan 2003 - 4 levels)
        LEVEL_INFO = {
            0: ("🔴 No Disclosure", 0),
            1: ("🟠 General", 1),
            2: ("🟡 Non-Quantitative", 2),
            3: ("🟢 Quantitative", 3),
        }

        # Load tất cả disclosure
        all_disc = {}
        for f in disclosure_files:
            tag = Path(f).stem.replace("disclosure__", "")
            all_disc[tag] = pd.read_csv(f)

        # ===== Bảng tổng hợp Disclosure Score =====
        st.markdown("#### Bảng tổng hợp (Cormier & Magnan 2003)")
        summary_rows = []
        for tag, df in all_disc.items():
            total = len(df)
            counts = df['disclosure_level'].value_counts().to_dict()
            # Disclosure Score chuẩn hóa = tổng raw / (3 × N)
            total_raw = df['level_score'].sum()
            disc_score = total_raw / (3 * total) if total > 0 else 0
            quant_ratio = (counts.get(3, 0) / total) * 100

            summary_rows.append({
                "Model": tag,
                "Disclosure Score": round(disc_score, 4),
                "Quantitative Ratio (%)": round(quant_ratio, 2),
                "L0 (No)": counts.get(0, 0),
                "L1 (General)": counts.get(1, 0),
                "L2 (Non-Quant)": counts.get(2, 0),
                "L3 (Quant)": counts.get(3, 0),
            })
        df_summary_disc = pd.DataFrame(summary_rows)
        st.dataframe(df_summary_disc, use_container_width=True, hide_index=True)

        # ===== Biểu đồ phân bố Levels (stacked bar) =====
        st.markdown("#### Phân bố Levels theo Model")
        level_cols = ["L0 (No)", "L1 (General)", "L2 (Non-Quant)", "L3 (Quant)"]
        df_stack = df_summary_disc[["Model"] + level_cols].melt(
            id_vars=["Model"], var_name="Level", value_name="Count"
        )
        fig_stack = px.bar(
            df_stack, x="Model", y="Count", color="Level", barmode="stack",
            text="Count",
            color_discrete_map={
                "L0 (No)": "#ef4444",
                "L1 (General)": "#f97316",
                "L2 (Non-Quant)": "#eab308",
                "L3 (Quant)": "#22c55e",
            },
            height=450,
        )
        fig_stack.update_traces(textposition='inside')
        fig_stack.update_layout(
            yaxis_title="Số queries",
            legend_title="Disclosure Level",
        )
        st.plotly_chart(fig_stack, use_container_width=True)

        # ===== So sánh Disclosure Score =====
        st.markdown("#### Disclosure Score & Quantitative Ratio")
        col1, col2 = st.columns(2)

        with col1:
            fig_score = px.bar(
                df_summary_disc, x="Model", y="Disclosure Score",
                text=df_summary_disc["Disclosure Score"].apply(lambda x: f"{x:.4f}"),
                color="Model",
                color_discrete_sequence=px.colors.qualitative.Set2,
                height=400,
            )
            fig_score.update_traces(textposition='outside')
            fig_score.update_layout(yaxis_range=[0, 1.0],
                                    showlegend=False,
                                    title="Disclosure Score (0-1, càng cao càng tốt)")
            st.plotly_chart(fig_score, use_container_width=True)

        with col2:
            fig_quant = px.bar(
                df_summary_disc, x="Model", y="Quantitative Ratio (%)",
                text=df_summary_disc["Quantitative Ratio (%)"].apply(lambda x: f"{x:.1f}%"),
                color="Model",
                color_discrete_sequence=px.colors.qualitative.Pastel2,
                height=400,
            )
            fig_quant.update_traces(textposition='outside')
            fig_quant.update_layout(yaxis_range=[0, 105],
                                    showlegend=False,
                                    title="% queries đạt Level 3 (Quantitative - có value + year)")
            st.plotly_chart(fig_quant, use_container_width=True)

        # ===== Model dẫn đầu =====
        st.markdown("#### 🏆 Model dẫn đầu")
        col1, col2 = st.columns(2)
        with col1:
            best_score_idx = df_summary_disc["Disclosure Score"].idxmax()
            st.metric(
                label="Disclosure Score cao nhất",
                value=f"{df_summary_disc.loc[best_score_idx, 'Disclosure Score']:.4f}",
                delta=f"🏆 {df_summary_disc.loc[best_score_idx, 'Model']}",
            )
        with col2:
            best_quant_idx = df_summary_disc["Quantitative Ratio (%)"].idxmax()
            st.metric(
                label="Quantitative Ratio cao nhất",
                value=f"{df_summary_disc.loc[best_quant_idx, 'Quantitative Ratio (%)']:.2f}%",
                delta=f"🏆 {df_summary_disc.loc[best_quant_idx, 'Model']}",
            )

        # ===== Chi tiết per-query =====
        st.markdown("---")
        st.markdown("#### 🔍 Chi tiết Disclosure Level theo từng query")
        selected_disc_model = st.selectbox(
            "Chọn model để xem chi tiết:",
            list(all_disc.keys()),
            key="disc_detail",
        )
        st.dataframe(all_disc[selected_disc_model], use_container_width=True, hide_index=True)


# ==============================================================================
# TAB 5: RAGAS - GENERATION QUALITY (Phase 3)
# ==============================================================================
with tab5:
    st.markdown("### 🎯 RAGAS - Đánh giá chất lượng Generation")
    st.caption("3 metrics theo paper RAGAS (Es et al. 2023) — đo chất lượng văn bản LLM sinh ra")

    gen_files = sorted(glob.glob("generation__*.csv"))
    if not gen_files:
        st.warning("⚠️ Chưa có file `generation__*.csv`. Chạy `python compare.py` trước.")
    else:
        # Giải thích metrics
        with st.expander("📚 Giải thích 4 metrics"):
            st.markdown("""
            - **Faithfulness** (Trung thực): % value LLM trích có thật trong contexts gốc. Cao = LLM không bịa.
            - **Answer Relevancy** (Liên quan): Mức độ câu trả lời liên quan đến câu hỏi.
            - **Semantic Similarity** (TF-IDF): So sánh lexical giữa pred và GT (nhanh, đơn giản).
            - **BERTScore F1** (Semantic chuẩn): So sánh contextual embeddings dùng XLM-RoBERTa (chuẩn paper).

            **Paper sources:**
            - RAGAS: Es et al. (2023) arXiv:2309.15217
            - BERTScore: Zhang et al. (2020) ICLR
            """)

        # Load tất cả generation
        all_gen = {}
        for f in gen_files:
            tag = Path(f).stem.replace("generation__", "")
            all_gen[tag] = pd.read_csv(f)

        # Check có cột BERTScore không (dữ liệu cũ không có)
        has_bertscore = any('bertscore_f1' in df.columns for df in all_gen.values())

        # ===== Bảng trung bình metrics =====
        if has_bertscore:
            st.markdown("#### Bảng trung bình 4 metrics (có BERTScore)")
        else:
            st.markdown("#### Bảng trung bình 3 metrics (chạy lại `compare.py` để có BERTScore)")

        summary_gen = []
        for tag, df in all_gen.items():
            row = {
                "Model": tag,
                "Faithfulness (%)": round(df['faithfulness'].mean() * 100, 2),
                "Answer Relevancy (%)": round(df['answer_relevancy'].mean() * 100, 2),
            }
            if 'bertscore_f1' in df.columns:
                row["BERTScore F1 (%)"] = round(df['bertscore_f1'].mean() * 100, 2)
            summary_gen.append(row)
        df_gen_summary = pd.DataFrame(summary_gen)
        st.dataframe(
            df_gen_summary.style.format({c: "{:.2f}%" for c in df_gen_summary.columns if c != "Model"}),
            use_container_width=True,
            hide_index=True,
        )

        # ===== Bar chart so sánh metrics =====
        st.markdown("#### Biểu đồ so sánh")
        gen_chart_cols = ["Faithfulness (%)", "Answer Relevancy (%)"]
        if has_bertscore:
            gen_chart_cols.append("BERTScore F1 (%)")
        df_gen_long = df_gen_summary[["Model"] + gen_chart_cols].melt(
            id_vars=["Model"], var_name="Metric", value_name="Score"
        )
        fig_gen = px.bar(
            df_gen_long, x="Metric", y="Score", color="Model", barmode="group",
            text=df_gen_long["Score"].apply(lambda x: f"{x:.1f}%"),
            color_discrete_sequence=px.colors.qualitative.Set2,
            height=450,
        )
        fig_gen.update_traces(textposition='outside')
        fig_gen.update_layout(yaxis_title="Điểm (%)", yaxis_range=[0, 110])
        st.plotly_chart(fig_gen, use_container_width=True)

        # ===== Radar chart so sánh 3 model =====
        st.markdown("#### Radar Chart - So sánh trực quan")
        fig_radar = go.Figure()
        for _, row in df_gen_summary.iterrows():
            fig_radar.add_trace(go.Scatterpolar(
                r=[row[c] for c in gen_chart_cols],
                theta=[c.replace(" (%)", "") for c in gen_chart_cols],
                fill='toself',
                name=row['Model'],
            ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            showlegend=True,
            height=450,
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        # ===== Best model badges =====
        st.markdown("#### 🏆 Model dẫn đầu mỗi metric")
        cols = st.columns(len(gen_chart_cols))
        for i, metric in enumerate(gen_chart_cols):
            with cols[i]:
                best_idx = df_gen_summary[metric].idxmax()
                st.metric(
                    label=metric,
                    value=f"{df_gen_summary.loc[best_idx, metric]:.2f}%",
                    delta=f"🏆 {df_gen_summary.loc[best_idx, 'Model']}",
                )

        # ===== Chi tiết per-query =====
        st.markdown("---")
        st.markdown("#### 🔍 Chi tiết RAGAS metrics theo từng query")
        selected_gen_model = st.selectbox(
            "Chọn model:",
            list(all_gen.keys()),
            key="gen_detail",
        )
        df_detail = all_gen[selected_gen_model].copy()
        df_detail['faithfulness'] = (df_detail['faithfulness'] * 100).round(2)
        df_detail['answer_relevancy'] = (df_detail['answer_relevancy'] * 100).round(2)
        df_detail['semantic_similarity'] = (df_detail['semantic_similarity'] * 100).round(2)
        rename_map = {
            'faithfulness': 'Faithfulness (%)',
            'answer_relevancy': 'Answer Relevancy (%)',
        }
        if 'bertscore_f1' in df_detail.columns:
            df_detail['bertscore_f1'] = (df_detail['bertscore_f1'] * 100).round(2)
            rename_map['bertscore_f1'] = 'BERTScore F1 (%)'
        df_detail.rename(columns=rename_map, inplace=True)
        st.dataframe(df_detail, use_container_width=True, hide_index=True)


# ==============================================================================
# FOOTER
# ==============================================================================
st.markdown("---")
st.caption("📚 Nguyễn Cao Ngọc Đức - 22110116 - GRI Information Extraction với LLM + RAG")
