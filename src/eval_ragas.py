"""Offline evaluation with Ragas (faithfulness + answer relevancy)."""
import logging

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import answer_relevancy, faithfulness

from src.chain import build_rag_chain, get_llm
from src.index import get_embeddings, index_corpus
from src.retriever import build_hybrid_retriever, build_reranked_retriever

logger = logging.getLogger(__name__)

DEFAULT_TEST_SET = [
    {
        "question": "What is the refund policy?",
        "ground_truth": "Customers may request a full refund within 30 days of purchase.",
    },
    {
        "question": "How do I contact support?",
        "ground_truth": "Email support@acme.example or call 1-800-555-0199.",
    },
]


def run_eval(test_rows: list[dict] | None = None) -> dict:
    test_rows = test_rows or DEFAULT_TEST_SET

    parent_retriever, corpus = index_corpus()
    hybrid = build_hybrid_retriever(parent_retriever, corpus)
    retriever = build_reranked_retriever(hybrid)
    chain = build_rag_chain(retriever)

    questions, answers, contexts, ground_truths = [], [], [], []

    for row in test_rows:
        q = row["question"]
        docs = retriever.invoke(q)
        ctx = "\n\n".join(d.page_content for d in docs)
        ans = chain({"input": q, "chat_history": []})

        questions.append(q)
        answers.append(ans)
        contexts.append([ctx])
        ground_truths.append(row.get("ground_truth", ""))

    dataset = Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
    )

    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy],
        llm=get_llm(),
        embeddings=get_embeddings(),
    )
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    scores = run_eval()
    print(scores)
