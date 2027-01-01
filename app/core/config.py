
import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL")

EMBEDDING_MODEL = "gemini-embedding-001"

CHROMA_DB_PATH = "./chroma_db"
CHROMA_COLLECTION_NAME = "advanced_gemini_rag"

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is missing from .env")

if not GEMINI_CHAT_MODEL:
    raise ValueError("GEMINI_CHAT_MODEL is missing from .env")
