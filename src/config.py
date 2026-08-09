# from pathlib import Path

# import truststore
# from dotenv import load_dotenv

# truststore.inject_into_ssl()



# BASE_DIR = Path(__file__).resolve().parent.parent

# DATA_DIR = BASE_DIR / "data"
# CHROMA_DIR = BASE_DIR / "chroma_db"

# COLLECTION_NAME = "company_policies"

# EMBEDDING_MODEL = "text-embedding-3-small"
# CHAT_MODEL = "gpt-5-mini"

# TOP_K = 4


# load_dotenv(BASE_DIR / ".env")

import truststore

truststore.inject_into_ssl()


from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "company_policies"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 4