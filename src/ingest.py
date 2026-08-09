from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import DATA_DIR
from src.vector_store import get_vector_store


def load_documents() -> list[Document]:
    documents: list[Document] = []

    for file_path in sorted(DATA_DIR.glob("*.md")):
        text = file_path.read_text(encoding="utf-8")

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": file_path.name,
                },
            )
        )

    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=75,
        add_start_index=True,
    )

    return splitter.split_documents(documents)


def ingest_documents() -> None:
    documents = load_documents()

    if not documents:
        raise RuntimeError(
            f"No Markdown documents found in {DATA_DIR}"
        )

    chunks = split_documents(documents)

    vector_store = get_vector_store()

    ids = [
        f"{chunk.metadata['source']}:{chunk.metadata['start_index']}"
        for chunk in chunks
    ]

    vector_store.add_documents(
        documents=chunks,
        ids=ids,
    )

    print(f"Loaded documents: {len(documents)}")
    print(f"Created chunks: {len(chunks)}")
    print("Ingestion complete.")


if __name__ == "__main__":
    ingest_documents()