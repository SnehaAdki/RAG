from pathlib import Path

import chromadb
import pymupdf
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "chroma_db"

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# ChromaDB 0.3.x uses Client(Settings(...)) for local persistence.
client = chromadb.Client(
    Settings(
        chroma_db_impl="duckdb+parquet",
        persist_directory=str(CHROMA_DIR),
        anonymized_telemetry=False,
    )
)

collection = client.get_or_create_collection(name="documents")


## output. should be 
# [
#     (1, "Text from page one..."),
#     (3, "Text from page three...")
# ]
def extract_text(pdf_path):
    with pymupdf.open(pdf_path) as doc:
        return [
            (page_number + 1, page.get_text())
            for page_number, page in enumerate(doc)
            if page.get_text().strip()
        ]



# chunk_text("ABCDEFGHIJ", chunk_size=6, overlap=2)
# [
#     "ABCDEF",
#     "EFGHIJ"
# ]
def chunk_text(text, chunk_size=800, overlap=100):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def ingest_pdf(pdf_path):
    pages = extract_text(pdf_path)
    for page_number, text in pages:
        chunks = chunk_text(text)
        embeddings = model.encode(chunks).tolist()
        ids = [
            f"{Path(pdf_path).stem}_p{page_number}_c{i}"
            for i in range(len(chunks))
        ]
        metadata = [
            {"source": Path(pdf_path).name, "page": page_number}
            for _ in chunks
        ]
        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadata,
        )

    client.persist()
    print("Document ingestion completed!")


if __name__ == "__main__":
    ingest_pdf(BASE_DIR / "local-rag" / "documents" / "sample.pdf")