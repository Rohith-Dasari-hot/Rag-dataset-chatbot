"""Central settings. Every value can be overridden with an environment variable or .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_PATH = Path(os.getenv("DATA_PATH") or BASE_DIR / "data" / "college_faq.csv")
INDEX_DIR = BASE_DIR / "index"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") or "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b"
TOP_K = int(os.getenv("TOP_K") or 3)
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD") or 0.35)

FALLBACK = "I could not find this information in the provided dataset."
