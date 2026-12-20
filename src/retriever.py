import os
import pickle
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from src.config import (
    FAISS_INDEX_DIR,
    CHUNKS_FILE,
    EMBEDDING_MODEL,
    LLM_MODEL,
    TOP_K_DENSE,
    TOP_K_SPARSE,
    HYBRID_WEIGHTS,
)

PROMPT_TEMPLATE = ChatPromptTemplate.from_template(
    """You are an analytical assistant for the Invest Telangana Global Summit 2026 Report.
Answer the user's question strictly using the provided context below.
If the answer is not found in the context, reply: "This information is not available in the Invest Telangana Global Summit 2026 Report."
Always keep your answer concise and factual.

Context:
{context}

Question: {question}

Answer:"""
)


def load_hybrid_retriever():
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = FAISS.load_local(
        str(FAISS_INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K_DENSE})

    with open(CHUNKS_FILE, "rb") as f:
        chunks = pickle.load(f)

    sparse_retriever = BM25Retriever.from_documents(chunks)
    sparse_retriever.k = TOP_K_SPARSE

    return EnsembleRetriever(
        retrievers=[dense_retriever, sparse_retriever],
        weights=HYBRID_WEIGHTS,
    )


def generate_answer(question: str):
    load_dotenv(override=True)
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY is missing in your .env file.")

    retriever = load_hybrid_retriever()
    docs = retriever.invoke(question)

    context = "\n\n".join(
        [
            f"[Page {doc.metadata.get('page', 'N/A') + 1} | Chunk {doc.metadata.get('chunk_id', 'N/A')}]\n{doc.page_content}"
            for doc in docs
        ]
    )

    llm = ChatGroq(
        model=LLM_MODEL,
        groq_api_key=api_key,
        temperature=0.0,
    )

    chain = PROMPT_TEMPLATE | llm
    response = chain.invoke({"context": context, "question": question})
    return response.content, docs