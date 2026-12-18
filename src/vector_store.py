
import chromadb
from pathlib import Path

from sentence_transformers import SentenceTransformer
from src.chunking import create_chunks


BASE_DIR = Path(__file__).resolve().parent.parent

CHROMA_DIR = BASE_DIR / "data" / "chroma_db"

COLLECTION_NAME = "deduplicated_documents"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_chroma_client():

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    return client


def get_collection():

    client = get_chroma_client()

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "description": "Approved documents for RAG retrieval",
            "hnsw:space": "cosine"
        }
    )

    return collection


def generate_embeddings(chunks):

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    texts = [
        chunk["text"] for chunk in chunks
    ]

    print("Generating embeddings...")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    print(f"Embedding dimensions: {embeddings.shape[1]}")

    return embeddings


def store_chunks():

    chunks = create_chunks()

    if not chunks:
        print("No approved chunks available.")
        return

    collection = get_collection()

    embeddings = generate_embeddings(chunks)

    print("\nStoring chunks in ChromaDB...")

    collection.upsert(
        ids=[
            chunk["chunk_id"] for chunk in chunks
        ],
        documents=[
            chunk["text"] for chunk in chunks
        ],
        embeddings=embeddings.tolist(),
        metadatas=[
            {
                "source_file": chunk["source_file"],
                "chunk_index": chunk["chunk_index"]
            }
            for chunk in chunks
        ]
    )

    print("\n========== VECTOR STORE REPORT ==========")

    print(f"Chunks processed: {len(chunks)}")
    print(f"Total stored chunks: {collection.count()}")
    print(f"Collection name: {collection.name}")


def show_collection_info():

    collection = get_collection()

    print("\n========== CHROMADB COLLECTION ==========")

    print(f"Collection name: {collection.name}")
    print(f"Total stored chunks: {collection.count()}")


if __name__ == "__main__":
    store_chunks()
