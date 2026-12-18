
import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

from src.vector_store import get_collection, MODEL_NAME

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
TOP_K = 3

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing from your .env file.")

client = Groq(api_key=GROQ_API_KEY)

print("Loading embedding model...")
embedding_model = SentenceTransformer(MODEL_NAME)


def retrieve_context(query, top_k=TOP_K):
    collection = get_collection()

    if collection.count() == 0:
        return [], []

    query_embedding = embedding_model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    retrieved_chunks = []

    for document, metadata, distance in zip(
        documents, metadatas, distances
    ):
        retrieved_chunks.append({
            "text": document,
            "source_file": metadata["source_file"],
            "chunk_index": metadata["chunk_index"],
            "similarity": 1 - distance
        })

    return retrieved_chunks, documents


def generate_answer(query):
    print("\nRetrieving relevant documents...")

    retrieved_chunks, documents = retrieve_context(query)

    if not documents:
        print("No relevant documents found.")
        return

    context_parts = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        context_parts.append(
            f"Source {index}: {chunk['source_file']}\n"
            f"Content: {chunk['text']}"
        )

    context = "\n\n".join(context_parts)

    print("\nGenerating answer using Groq...")

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a document-based question answering assistant. "
                    "Answer the user's question using only the provided context. "
                    "If the context does not contain enough information, "
                    "clearly say that the answer is not available in the "
                    "provided documents. Do not invent facts."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Context:\n{context}\n\n"
                    f"Question: {query}\n\n"
                    "Provide a clear and informative answer."
                )
            }
        ],
        temperature=0.2,
        max_completion_tokens=1024,
        include_reasoning=False
    )

    answer = response.choices[0].message.content

    print("\n========== RAG ANSWER ==========")
    print(answer)

    print("\n========== SOURCES ==========")

    for index, chunk in enumerate(retrieved_chunks, start=1):
        print(f"\nSource {index}: {chunk['source_file']}")
        print(f"Chunk index: {chunk['chunk_index']}")
        print(f"Similarity: {chunk['similarity']:.4f}")


if __name__ == "__main__":
    print("\n========== DOCUMENT RAG SYSTEM ==========")

    while True:
        query = input("\nEnter your question (or 'exit'): ").strip()

        if query.lower() == "exit":
            print("RAG session ended.")
            break

        if not query:
            print("Please enter a valid question.")
            continue

        try:
            generate_answer(query)
        except Exception as error:
            print(f"\nAn error occurred: {error}")
