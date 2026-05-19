"""History-aware retrieval and grounded LCEL generation chain."""
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from src.config import settings

SYSTEM_GROUNDED = """You are a precise document assistant.

Rules:
1. Answer ONLY using the provided context.
2. If the context is insufficient, say: "I don't have enough information in the documents."
3. Do not invent facts, dates, or names.
4. Cite sources inline as [source: filename] when possible.
"""

CONDENSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user question as a standalone search query. "
            "Preserve meaning. Do not answer.",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_GROUNDED),
        MessagesPlaceholder("chat_history"),
        (
            "human",
            "Context:\n{context}\n\nQuestion: {input}\n\nAnswer:",
        ),
    ]
)


def get_llm():
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        return ChatOpenAI(model="gpt-4o", temperature=0)
    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0,
    )


def format_docs(docs) -> str:
    blocks = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        name = source.split("\\")[-1].split("/")[-1]
        blocks.append(f"[{name}]\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def build_rag_chain(retriever):
    """LCEL chain: condense history -> retrieve -> grounded answer."""
    llm = get_llm()
    condense_chain = CONDENSE_PROMPT | llm | StrOutputParser()
    generate_chain = QA_PROMPT | llm | StrOutputParser()

    def run(inputs: dict) -> str:
        question: str = inputs["input"]
        history: list[BaseMessage] = inputs.get("chat_history") or []

        if history:
            search_query = condense_chain.invoke(
                {"input": question, "chat_history": history}
            )
        else:
            search_query = question

        docs = retriever.invoke(search_query)
        context = format_docs(docs)

        return generate_chain.invoke(
            {
                "input": question,
                "chat_history": history,
                "context": context,
            }
        )

    return run


def ask(
    chain,
    question: str,
    chat_history: list[BaseMessage] | None = None,
) -> str:
    return chain({"input": question, "chat_history": chat_history or []})
