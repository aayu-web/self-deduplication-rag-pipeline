
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from src.vector_store import MODEL_NAME

BASE_DIR = Path(__file__).resolve().parent.parent

CHROMA_DIR = BASE_DIR / "data" / "chroma_db"
INPUT_FILE = BASE_DIR / "data" / "processed" / "baseline_chunks.jsonl"

COLLECTION_NAME = "baseline_documents"


def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "description": "Baseline RAG collection without deduplication",
            "hnsw:space": "cosine"
        }
    )

    return collection


def load_chunks():
    chunks = []

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        for line in file:
            chunks.append(json.loads(line))

    return chunks


def store_baseline_chunks():
    chunks = load_chunks()

    if not chunks:
        print("No baseline chunks found.")
        return

    collection = get_collection()

    print("Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    texts = [chunk["text"] for chunk in chunks]

    print("Generating baseline embeddings...")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    print("Storing baseline chunks...")

    collection.upsert(
        ids=[chunk["chunk_id"] for chunk in chunks],
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=[
            {
                "source_file": chunk["source_file"],
                "chunk_index": chunk["chunk_index"]
            }
            for chunk in chunks
        ]
    )

    print("\n========== BASELINE VECTOR STORE REPORT ==========")
    print(f"Chunks processed: {len(chunks)}")
    print(f"Total stored chunks: {collection.count()}")
    print(f"Collection name: {collection.name}")


if __name__ == "__main__":
    store_baseline_chunks()
