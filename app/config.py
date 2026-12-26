
import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
HF_TOKEN = os.getenv("HF_TOKEN", "")

# API Endpoints (OpenAI-compatible)
GROQ_BASE_URL = "https://api.groq.com/openai/v1/chat/completions"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

# Models
FAST_MODEL = "openai/gpt-oss-20b"
HEAVY_MODEL = "openrouter/free"

# Thresholds
SIMILARITY_THRESHOLD = 0.92
COMPLEXITY_THRESHOLD = 40

# Storage Paths
CHROMA_DB_PATH = "./chroma_data"
SQLITE_DB_PATH = "./gateway_metrics.db"

# Model Pricing (USD per 1 million tokens)
MODEL_PRICING_PER_1M = {
    FAST_MODEL: {"input": 0.05, "output": 0.08},
    HEAVY_MODEL: {"input": 0.15, "output": 0.60},
}

# Currency Conversion
USD_TO_INR = 84.0

# Keywords that bypass the semantic cache (time-sensitive)
CACHE_BYPASS_KEYWORDS = [
    "today",
    "now",
    "current",
    "latest",
    "weather",
    "news",
    "price",
    "stock",
    "score",
    "live",
    "time",
]
