"""
================================================================================
config.py - Cấu hình cho OLLAMA LOCAL (không rate limit, không API key)
================================================================================

ƯU ĐIỂM SO VỚI OPENROUTER:
    - Không cần API key, không cần nạp tiền
    - Không có rate limit
    - Chạy hoàn toàn offline trên máy bạn
    - Đảm bảo bảo mật dữ liệu doanh nghiệp

YÊU CẦU:
    1. Cài Ollama: https://ollama.com/download
    2. Pull models:
        ollama pull llama3.1:8b
        ollama pull mistral:7b
        ollama pull gpt-oss:20b      # cần ~16GB VRAM
    3. Ollama chạy ngầm ở http://localhost:11434
================================================================================
"""

import os
from dataclasses import dataclass

# Không cần dotenv vì không có API key


@dataclass
class Config:
    # ==========================================================================
    # I/O PATHS
    # ==========================================================================
    INPUT_JSON: str = "input_data.json"
    GROUND_TRUTH_JSON: str = "ground_truth.json"
    OUTPUT_PREDICTIONS_JSON: str = "predictions.json"
    OUTPUT_EVAL_SUMMARY: str = "evaluation_summary.csv"
    OUTPUT_EVAL_DETAIL: str = "evaluation_detail.csv"

    # ==========================================================================
    # OLLAMA CONFIG
    # ==========================================================================
    OLLAMA_BASE_URL: str = "http://localhost:11434"

    # Model name theo định danh của Ollama
    # Pull trước: ollama pull <model_name>
    LLM_MODEL: str = "qwen2.5:7b"

    # Các model khác để so sánh:
    #   "llama3.1:8b"    - Meta Llama 3.1 8B (8GB, chạy CPU/GPU đều ổn)
    #   "mistral:7b"     - Mistral 7B (7GB)
    #   "gpt-oss:20b"    - OpenAI GPT-OSS 20B (13GB, cần GPU >=16GB VRAM hoặc 32GB RAM)

    LLM_TEMPERATURE: float = 0.0
    LLM_MAX_TOKENS: int = 800

    # KHÔNG có rate limit khi chạy local, đặt delay = 0
    LLM_CALL_DELAY: float = 0.0

    # Timeout cho Ollama (giây) - quan trọng vì model lớn chạy chậm
    OLLAMA_TIMEOUT: int = 300

    # ==========================================================================
    # EVALUATION CONFIG
    # ==========================================================================
    EVIDENCE_MATCH_THRESHOLD: float = 0.7

    # ==========================================================================
    # HELPERS
    # ==========================================================================
    @classmethod
    def validate(cls):
        """Check Ollama đang chạy + model đã pull về chưa."""
        import urllib.request
        import json

        # Test connection
        try:
            req = urllib.request.Request(f"{cls.OLLAMA_BASE_URL}/api/tags")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read())
                models = [m['name'] for m in data.get('models', [])]
        except Exception as e:
            raise EnvironmentError(
                f"Không kết nối được Ollama tại {cls.OLLAMA_BASE_URL}\n"
                f"Lỗi: {e}\n"
                f"Khắc phục:\n"
                f"  1. Cài Ollama: https://ollama.com/download\n"
                f"  2. Chạy `ollama serve` (hoặc Ollama tự chạy ngầm sau khi cài)\n"
                f"  3. Test: `curl http://localhost:11434/api/tags`"
            )

        # Check model đã pull về chưa
        if not any(cls.LLM_MODEL in m for m in models):
            raise EnvironmentError(
                f"Model '{cls.LLM_MODEL}' chưa được pull về Ollama.\n"
                f"Chạy: `ollama pull {cls.LLM_MODEL}`\n"
                f"Models hiện có: {models}"
            )

        # Check input files
        for p in [cls.INPUT_JSON, cls.GROUND_TRUTH_JSON]:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Không tìm thấy {p}")
        return True


if __name__ == "__main__":
    print(f"Ollama URL : {Config.OLLAMA_BASE_URL}")
    print(f"Model      : {Config.LLM_MODEL}")
    print(f"Input      : {Config.INPUT_JSON}")
    print(f"GT         : {Config.GROUND_TRUTH_JSON}")
    try:
        Config.validate()
        print("✅ Ollama đang chạy + model đã sẵn sàng")
    except Exception as e:
        print(f"❌ {e}")
