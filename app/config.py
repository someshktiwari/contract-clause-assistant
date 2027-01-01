import os

from dotenv import load_dotenv

load_dotenv()

LLM_API_KEY = os.environ["LLM_API_KEY"]
LLM_BASE_URL = os.getenv(
    "LLM_BASE_URL",
    "https://generativelanguage.googleapis.com/v1beta/openai/",
)
APP_API_KEY = os.environ["APP_API_KEY"]

CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
CHROMA_PATH = os.getenv("CHROMA_PATH", "chroma")
REQUEST_BUDGET_USD = float(os.getenv("REQUEST_BUDGET_USD", "0.02"))

MAX_CLAUSE_CHARS = 6000
MAX_CONTEXT_CHARS = 9000
DEFAULT_TOP_K = 5
CANDIDATE_POOL_K = 10
RRF_K = 60
DEFAULT_RETRIEVAL_MODE = os.getenv("DEFAULT_RETRIEVAL_MODE", "hybrid_rerank")

# Pre-LLM abstention gates
DENSE_MIN_SIMILARITY = float(os.getenv("DENSE_MIN_SIMILARITY", "0.62"))
RERANK_MIN_SCORE = float(os.getenv("RERANK_MIN_SCORE", "-2.0"))

# Paid-tier list rates (USD per 1K tokens) for shadow cost tracking in monitor.py
CHAT_INPUT_COST_PER_1K = 0.0003
CHAT_OUTPUT_COST_PER_1K = 0.0025
EMBED_COST_PER_1K = 0.0
