from src.groundedness import evaluate_groundedness
from src.rag import ask


def print_sources(result) -> None:
    print("\nSOURCES")

    seen_sources: set[str] = set()

    for document in result.documents:
        source = document.metadata.get("source", "unknown")

        if source not in seen_sources:
            print(f"- {source}")
            seen_sources.add(source)


def main() -> None:
    print("=" * 60)
    print("RAG Groundedness Demo")
    print("=" * 60)

    while True:
        question = input(
            "\nAsk a question (or type 'exit'): "
        ).strip()

        if question.lower() in {"exit", "quit"}:
            break

        if not question:
            continue

        result = ask(question)

        print("\nANSWER")
        print(result.answer)

        print_sources(result)

        evaluation = evaluate_groundedness(result)

        print("\nGROUNDEDNESS")
        print(f"Verdict: {evaluation.verdict}")
        print(f"Score: {evaluation.score:.2f}")
        print(f"Explanation: {evaluation.explanation}")

        if evaluation.unsupported_claims:
            print("\nUNSUPPORTED CLAIMS")

            for claim in evaluation.unsupported_claims:
                print(f"- {claim}")


if __name__ == "__main__":
    main()