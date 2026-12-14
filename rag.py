import requests
import chromadb

from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
from pathlib import Path
from chromadb.config import Settings

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "chroma_db"

client = chromadb.Client(
    Settings(
        chroma_db_impl="duckdb+parquet",
        persist_directory=str(CHROMA_DIR),
        anonymized_telemetry=False,
    )
)
collection = client.get_collection(name="documents")


def retrieve_documents(question, top_k=3):
    query_embedding = model.encode(
        [question]
    ).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count())
    )
    return results


def generate_answer(question):
    results = retrieve_documents(question)
    breakpoint()
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    if not documents:
        return "No documents have been indexed yet."
    context = "\n\n".join(
        f"[Source {i + 1}: "
        f"{meta['source']}, page {meta['page']}]\n"
        f"{doc}"
        for i, (doc, meta) in enumerate(
            zip(documents, metadatas)
        )
    )
    prompt = f"""
    You are a document question-answering assistant.
    Answer the question using ONLY the provided context.
    If the answer is not available in the context,
    say: "I don't know based on the provided documents."
    Cite the source number for factual claims.
    Context:
    {context}
    Question:
    {question}
    Answer:
    """
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2:3b",
            "prompt": prompt,
            "stream": False
        },
        timeout=180
    )
    breakpoint()
    response.raise_for_status()
    return response.json()["response"]


if __name__ == "__main__":
    while True:
        question = input("\nAsk a question (or exit): ")
        if question.lower() == "exit":
            break
        answer = generate_answer(question)
        print("\nAnswer:", answer)