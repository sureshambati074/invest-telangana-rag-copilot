import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(override=True)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PDF_PATH = DATA_DIR / "Invest Telangana Global Summit 2026 Report.pdf"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
FAISS_INDEX_DIR = VECTORSTORE_DIR / "faiss_index"
CHUNKS_FILE = VECTORSTORE_DIR / "chunks.pkl"

# Distinct chunking & retrieval config
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
TOP_K_DENSE = 4
TOP_K_SPARSE = 4
HYBRID_WEIGHTS = [0.6, 0.4]  # [FAISS semantic, BM25 keyword]

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-20b"
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")