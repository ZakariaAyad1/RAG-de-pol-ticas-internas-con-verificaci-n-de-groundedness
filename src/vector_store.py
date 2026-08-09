# from langchain_chroma import Chroma
# from langchain_openai import OpenAIEmbeddings

# from src.config import (
#     CHROMA_DIR,
#     COLLECTION_NAME,
#     EMBEDDING_MODEL,
# )


# def get_embeddings() -> OpenAIEmbeddings:
#     return OpenAIEmbeddings(
#         model=EMBEDDING_MODEL,
#     )


# def get_vector_store() -> Chroma:
#     return Chroma(
#         collection_name=COLLECTION_NAME,
#         embedding_function=get_embeddings(),
#         persist_directory=str(CHROMA_DIR),
#     )

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
)


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={
            "device": "cpu",
        },
        encode_kwargs={
            "normalize_embeddings": True,
        },
    )


def get_vector_store() -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
    )