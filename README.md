# GRI Environmental Information Extraction with LLM + RAG

**Trích xuất thông tin môi trường theo chuẩn GRI từ báo cáo doanh nghiệp Việt Nam sử dụng LLM open-source + RAG**

Hệ thống chạy **hoàn toàn local** qua Ollama — **không cần API key**, **không có rate limit**, **không gửi data ra cloud**.

> 📚 **Sinh viên:** Nguyễn Cao Ngọc Đức — MSSV 22110116
> 🎓 **Đồ án tốt nghiệp** — Faculty of Information Technology

---

## 🎯 Tổng quan hệ thống

Hệ thống extract thông tin môi trường từ báo cáo phát triển bền vững (sustainability reports) của doanh nghiệp Việt Nam theo **22 mã GRI** (GRI 301-308). Sử dụng:

- **Paradigm Two-stage**: Yes/No classification (Stage 1) + Multi-value extraction (Stage 2)
- **3 LLM open-source** chạy local: Llama 3.1 8B, Mistral 7B, **Qwen 2.5 7B** (mặc định)
- **Bộ 11 metrics, 4 tier**: Classification + Multi-Value IE + RAGAS Generation + Disclosure Level

### 4 Đóng góp chính

| # | Đóng góp | Paper backing |
|---|---|---|
| 1 | **Context Reordering chữ U** chống Lost-in-the-Middle | Liu et al. 2023 (NeurIPS) |
| 2 | **Disclosure Level Scoring** tự động hóa | Cormier & Magnan 2003 |
| 3 | **Bộ 11 metrics 4 tier** toàn diện | RAGAS, BERTScore, MUC-6 |
| 4 | **100% local LLM** — bảo mật data doanh nghiệp VN | Ollama |

---

## ⚖️ Ưu điểm khi dùng Ollama (so với OpenAI/Anthropic/OpenRouter)

| Tiêu chí | Cloud API | **Ollama (local)** |
|---|---|---|
| API key | Cần | ❌ Không cần |
| Phí | $10+ | ✅ **Miễn phí** |
| Rate limit | Có | ❌ Không |
| Internet | Cần | ❌ Không cần |
| Bảo mật dữ liệu | Gửi qua cloud | ✅ **Hoàn toàn offline** |
| Tốc độ | Nhanh (cloud GPU) | Phụ thuộc máy |

---

## 🛠️ Cài đặt

### Bước 1: Cài Ollama

**Windows / macOS:** Tải tại https://ollama.com/download

**Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Sau khi cài, Ollama tự chạy ngầm ở `http://localhost:11434`.

Kiểm tra:
```bash
curl http://localhost:11434/api/tags
# → trả về JSON {"models":[...]}
```

### Bước 2: Pull 3 models LLM

```bash
ollama pull llama3.1:8b      # 4.7GB - Meta Llama 3.1 8B
ollama pull mistral:7b       # 4.1GB - Mistral 7B Instruct
ollama pull qwen2.5:7b       # 4.7GB - Alibaba Qwen 2.5 7B (recommended)
```

Tổng dung lượng: **~13.5GB**. RAM tối thiểu **8GB**.

Kiểm tra:
```bash
ollama list
```

### Bước 3: Cài Python dependencies

```bash
pip install -r requirements.txt
```

Dependencies chính:
- `requests`, `pandas` — core
- `streamlit`, `plotly` — dashboard
- `scikit-learn` — TF-IDF cho RAGAS metrics
- `bert-score`, `torch`, `transformers` — BERTScore F1 (lần đầu chạy sẽ download model XLM-RoBERTa ~1.1GB)

### Bước 4: Yêu cầu phần cứng

| Component | Tối thiểu | Khuyến nghị |
|---|---|---|
| **RAM** | 8 GB | 16-32 GB |
| **GPU** | Không bắt buộc | NVIDIA 6GB+ VRAM (RTX 3060/4060 trở lên) |
| **Disk** | 20 GB free | 30+ GB |
| **OS** | Windows 11 / macOS / Linux | - |

**Lưu ý GPU:** Ollama tự detect NVIDIA GPU. Trên RTX 4060 Laptop 8GB VRAM, mỗi query ~1-3s. Trên CPU thuần ~5-15s.

---

## 🚀 Cách chạy

### Kiểm tra setup

```bash
python config.py
# ✅ Ollama đang chạy + model đã sẵn sàng
```

### Chạy 1 model

```bash
python main.py all        # predict + evaluate
python main.py predict    # chỉ predict
python main.py evaluate   # chỉ evaluate (từ predictions.json đã có)
```

Đổi model trong `config.py`:
```python
LLM_MODEL: str = "qwen2.5:7b"   # hoặc "llama3.1:8b", "mistral:7b"
```

### So sánh cả 3 model (FULL benchmark)

```bash
python compare.py
```

Sẽ chạy lần lượt cả 3 model, đánh giá 4 tier metrics, xuất CSV chi tiết. Mất ~15-30 phút tùy phần cứng.

### Streamlit Dashboard (UI)

```bash
streamlit run app.py
```

Mở browser tại `http://localhost:8501`. Dashboard có **4 tabs**:

| Tab | Nội dung |
|---|---|
| 💬 **Đặt câu hỏi** | Gõ câu hỏi tự nhiên → AI tự match GRI → hiển thị câu trả lời + evidence highlight + Context Reordering visualization |
| 📊 **So sánh metrics** | Bar chart 4 metrics chính (Stage 1) |
| 📈 **Disclosure Level** | Stacked bar L0-L3 + Disclosure Score + Quantitative Ratio |
| 🎯 **RAGAS** | 4 metrics: Faithfulness, Relevancy, TF-IDF Similarity, BERTScore F1 |

### Xuất CSV log Context Reordering

```bash
python reorder_logger.py
```

Xuất 2 file:
- `reordering_log.csv` (220 dòng — chi tiết từng context vị trí trước/sau)
- `reordering_summary.csv` (22 dòng — tóm tắt mỗi query)

---

## 📁 Cấu trúc project

```
gri_v3/
├── config.py                    # Cấu hình Ollama
├── extractor.py                 # OllamaClient + Reordering chữ U + Two-stage extraction
├── evaluator.py                 # Tier 1+2: Classification + Multi-Value IE metrics
├── disclosure_scorer.py         # Tier 4: Disclosure Level (Cormier 2003)
├── generation_evaluator.py      # Tier 3: RAGAS + BERTScore
├── reorder_logger.py            # Xuất CSV log Reordering
├── main.py                      # Entry point (predict / evaluate / all)
├── compare.py                   # So sánh 3 LLM + xuất CSV tổng
├── app.py                       # Streamlit dashboard 4 tabs
│
├── input_data.json              # 22 query × top-K=10 contexts
├── ground_truth.json            # Ground truth (53 values)
│
├── requirements.txt
└── README.md
```

---

## 📊 Bộ 11 metrics — 4 Tier

### Tier 1: Classification (Stage 1 — Yes/No)

| Metric | Công thức | Paper |
|---|---|---|
| **Accuracy** | (TP+TN)/Total | Murphy 2012 |
| **Precision** | TP/(TP+FP) | Manning 2008 |
| **Recall** | TP/(TP+FN) | Manning 2008 |
| **F1** | 2·P·R/(P+R) | Van Rijsbergen 1979 |

### Tier 2: Multi-Value Information Extraction (Stage 2)

| Metric | Công thức | Paper |
|---|---|---|
| **Value Precision** | matched / predicted | MUC-6 1996 |
| **Value Recall** | matched / total_gt | CoNLL-2003 |
| **Value F1** | 2·P·R/(P+R) | Manning 2008 |
| **AccDE** | matched / n_yes_in_gt | ESGReveal Zou 2023 |

### Tier 3: Generation Quality (RAGAS + BERTScore)

| Metric | Đo gì | Paper |
|---|---|---|
| **Faithfulness** | % value LLM trích có thật trong contexts (chống bịa) | RAGAS Es et al. 2023 |
| **Answer Relevancy** | TF-IDF cosine query × answer | RAGAS Es et al. 2023 |
| **Semantic Similarity** | TF-IDF cosine pred × GT (nhanh, lexical) | Manning 2008 |
| **BERTScore F1** | XLM-RoBERTa contextual embeddings (semantic) | Zhang et al. 2020 ICLR |

### Tier 4: Disclosure Level (Cormier & Magnan 2003)

| Level | Tên | Raw score | Điều kiện |
|---|---|---|---|
| 🔴 **L0** | No Disclosure | 0 | answer = "no" |
| 🟠 **L1** | General | 1 | yes, no values |
| 🟡 **L2** | Non-Quantitative | 2 | values, no year |
| 🟢 **L3** | Quantitative | 3 | values + year |

**Disclosure Score** = Σ raw / (3 × N queries) → chuẩn hóa [0, 1]
**Quantitative Ratio** = % queries đạt Level 3

---

## 🏆 Kết quả thực nghiệm (Qwen 2.5 7B — best)

### Stage 1 — Classification

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Llama 3.1 8B | 72.73% | 75.00% | 85.71% | 80.00% |
| Mistral 7B | 62.50% | 85.71% | 54.55% | 66.67% |
| **Qwen 2.5 7B** | **72.73%** | 72.22% | **92.86%** 🥇 | **81.25%** 🥇 |

### Disclosure & RAGAS (Qwen 2.5 7B)

| Metric | Score |
|---|---|
| **Disclosure Score** | **0.65** 🥇 |
| **Quantitative Ratio** | **55%** |
| **Faithfulness** | ~88% |
| **BERTScore F1** | ~78% |

**Kết luận:** Qwen 2.5 7B dẫn đầu 4/5 metrics quan trọng — model được khuyến nghị cho task IE tiếng Việt.

---

## 📚 So sánh với paper hiện có

| Tiêu chí | ESGReveal 2024 | ESGenius 2025 | ESGBench 2025 | **Bài này** |
|---|---|---|---|---|
| Ngôn ngữ | English | English | English | **Vietnamese** |
| LLM | GPT-4 (paid) | Mix (50 model) | Mix | **3 open-source local** |
| Số metrics | 1 (AccDE) | 1 (Accuracy) | 4 | **11 / 4 tier** |
| Context Reordering | ❌ | ❌ | ❌ | ✅ **U-shape** |
| Disclosure scoring | ❌ | ❌ | ❌ | ✅ **Cormier 2003** |
| On-premise | ❌ | Mix | Mix | ✅ **100%** |

---

## 🔧 Troubleshooting

### `Connection refused localhost:11434`
Ollama chưa chạy:
- **Windows/macOS**: Mở app Ollama
- **Linux**: `ollama serve`

### `Model not found`
Pull model trước:
```bash
ollama pull qwen2.5:7b
```

### Model chạy chậm trên CPU
- Đảm bảo GPU NVIDIA + driver mới nhất
- Hoặc giảm xuống Mistral 7B (nhẹ hơn Llama 8B)

### BERTScore lần đầu chạy rất chậm
Đúng — lần đầu download model XLM-RoBERTa ~1.1GB. Các lần sau model được cache, chạy rất nhanh.

### Streamlit dashboard không hiển thị data
Đảm bảo các file CSV nằm cùng folder app.py:
- `disclosure__<model>.csv`
- `generation__<model>.csv`
- `evaluation_summary__<model>.csv`

Chạy `python compare.py` để generate đủ CSV.

### Lỗi `import bert_score`
```bash
pip install bert-score torch transformers
```

---

## 📖 References

1. **Cormier, D., & Magnan, M. (2003).** Environmental reporting management: A continental European perspective. *Journal of Accounting and Public Policy*, 22(1), 43-62.
2. **Es, S., et al. (2023).** RAGAS: Automated Evaluation of Retrieval-Augmented Generation. *arXiv:2309.15217*.
3. **Liu, N. F., et al. (2023).** Lost in the Middle: How Language Models Use Long Contexts. *arXiv:2307.03172*.
4. **Manning, C. D., Raghavan, P., & Schütze, H. (2008).** Introduction to Information Retrieval. Cambridge University Press.
5. **Zhang, T., et al. (2020).** BERTScore: Evaluating Text Generation with BERT. *ICLR*.
6. **Zou, Y., et al. (2024).** ESGReveal: An LLM-based approach for extracting structured data from ESG reports. *Journal of Cleaner Production*.
7. **GRI Standards (2021).** Global Reporting Initiative — Universal Standards.

---

## 📝 License & Citation

Đồ án tốt nghiệp — chỉ sử dụng cho mục đích học thuật.

Nếu sử dụng code/ý tưởng từ project này, vui lòng cite:

```
Nguyen Cao Ngoc Duc (2026). Extraction of Environmental Performance Information
from Corporate Annual Reports Following GRI Standards Using LLM and RAG.
Graduation Thesis, Faculty of Information Technology.
```
