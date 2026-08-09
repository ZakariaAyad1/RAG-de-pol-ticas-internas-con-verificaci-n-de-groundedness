from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

from src.config import CHAT_MODEL, TOP_K
from src.prompts import RAG_SYSTEM_PROMPT
from src.vector_store import get_vector_store


@dataclass
class RAGResult:
    question: str
    answer: str
    documents: list[Document]


def format_context(documents: list[Document]) -> str:
    parts: list[str] = []

    for index, document in enumerate(documents, start=1):
        source = document.metadata.get("source", "unknown")

        parts.append(
            f"""[SOURCE {index}]
File: {source}

{document.page_content}
"""
        )

    return "\n".join(parts)


def ask(question: str) -> RAGResult:
    vector_store = get_vector_store()

    documents = vector_store.similarity_search(
        query=question,
        k=TOP_K,
    )

    context = format_context(documents)

    model = ChatOpenAI(
        model=CHAT_MODEL,
    )

    response = model.invoke(
        [
            (
                "system",
                RAG_SYSTEM_PROMPT,
            ),
            (
                "human",
                f"""Context:

{context}

Question:
{question}
""",
            ),
        ]
    )

    return RAGResult(
        question=question,
        answer=response.content,
        documents=documents,
    )