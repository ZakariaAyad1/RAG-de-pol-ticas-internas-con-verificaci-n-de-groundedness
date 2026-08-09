from typing import Literal

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

from src.config import CHAT_MODEL
from src.prompts import GROUNDEDNESS_SYSTEM_PROMPT
from src.rag import RAGResult, format_context


class GroundednessEvaluation(BaseModel):
    verdict: Literal["grounded", "partially_grounded", "not_grounded"]

    score: float = Field(
        ge=0.0,
        le=1.0,
        description="0 means unsupported; 1 means fully supported.",
    )

    explanation: str

    unsupported_claims: list[str]


def evaluate_groundedness(
    rag_result: RAGResult,
) -> GroundednessEvaluation:
    context = format_context(rag_result.documents)

    model = ChatOpenAI(
        model=CHAT_MODEL,
    )

    evaluator = model.with_structured_output(
        GroundednessEvaluation
    )

    evaluation = evaluator.invoke(
        [
            (
                "system",
                GROUNDEDNESS_SYSTEM_PROMPT,
            ),
            (
                "human",
                f"""Evidence:

{context}

Question:
{rag_result.question}

Answer:
{rag_result.answer}

Evaluate whether every factual claim in the answer is supported by the evidence.
""",
            ),
        ]
    )

    return evaluation