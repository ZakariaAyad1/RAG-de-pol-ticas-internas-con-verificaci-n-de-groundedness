from src.config import TOP_K
from src.vector_store import get_vector_store


def search(question: str) -> None:
    vector_store = get_vector_store()

    results = vector_store.similarity_search_with_score(
        query=question,
        k=TOP_K,
    )

    print("\nQUESTION")
    print(question)

    print("\nRETRIEVED DOCUMENTS")

    for index, (document, score) in enumerate(
        results,
        start=1,
    ):
        print(f"\n--- Result {index} ---")
        print(
            f"Source: "
            f"{document.metadata.get('source', 'unknown')}"
        )
        print(f"Score: {score:.4f}")
        print()
        print(document.page_content)


def main() -> None:
    while True:
        question = input(
            "\nAsk a question (or type 'exit'): "
        ).strip()

        if question.lower() in {"exit", "quit"}:
            break

        if not question:
            continue

        search(question)


if __name__ == "__main__":
    main()