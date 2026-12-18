
from sentence_transformers import SentenceTransformer

from src.vector_store import get_collection, MODEL_NAME


TOP_K = 3


def load_embedding_model():

    return SentenceTransformer(MODEL_NAME)


def search_documents(query, top_k=TOP_K):

    if not query.strip():
        print("Please enter a valid query.")
        return

    collection = get_collection()

    if collection.count() == 0:
        print("The vector database is empty.")
        return

    model = load_embedding_model()

    print("\nGenerating query embedding...")

    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    print("Searching ChromaDB...")

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    print("\n========== RETRIEVAL RESULTS ==========")

    for index in range(len(results["documents"][0])):

        document = results["documents"][0][index]
        metadata = results["metadatas"][0][index]
        distance = results["distances"][0][index]

        similarity = 1 - distance

        print(f"\nResult {index + 1}")
        print(f"Source: {metadata['source_file']}")
        print(f"Chunk index: {metadata['chunk_index']}")
        print(f"Cosine similarity: {similarity:.4f}")
        print(f"Content:\n{document}")
        print("-" * 50)


if __name__ == "__main__":

    print("========== RAG DOCUMENT SEARCH ==========")

    while True:

        query = input("\nEnter your question (or 'exit'): ").strip()

        if query.lower() == "exit":
            print("Search session ended.")
            break

        search_documents(query)
