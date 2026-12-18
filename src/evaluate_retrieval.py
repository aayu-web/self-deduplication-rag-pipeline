
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

from src.vector_store import get_collection, MODEL_NAME

BASE_DIR = Path(__file__).resolve().parent.parent
EVALUATION_FILE = BASE_DIR / "data" / "evaluation_questions.json"

TOP_K = 3


def load_evaluation_questions():
    with open(EVALUATION_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def evaluate_retrieval():
    collection = get_collection()

    if collection.count() == 0:
        print("ChromaDB collection is empty.")
        return

    questions = load_evaluation_questions()

    print("Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    precision_scores = []
    recall_scores = []
    reciprocal_ranks = []

    print("\n========== RETRIEVAL EVALUATION ==========")

    for item in questions:
        query = item["question"]
        expected_source = item["expected_source"]

        query_embedding = model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(TOP_K, collection.count()),
            include=["documents", "metadatas", "distances"]
        )

        retrieved_sources = []

        for metadata in results["metadatas"][0]:
            source = metadata["source_file"]

            if source not in retrieved_sources:
                retrieved_sources.append(source)

        relevant_sources = {expected_source}

        retrieved_top_k = retrieved_sources[:TOP_K]

        relevant_retrieved = sum(
            1 for source in retrieved_top_k
            if source in relevant_sources
        )

        precision = (
            relevant_retrieved / len(retrieved_top_k)
            if retrieved_top_k else 0
        )

        recall = relevant_retrieved / len(relevant_sources)

        reciprocal_rank = 0

        for rank, source in enumerate(retrieved_top_k, start=1):
            if source in relevant_sources:
                reciprocal_rank = 1 / rank
                break

        precision_scores.append(precision)
        recall_scores.append(recall)
        reciprocal_ranks.append(reciprocal_rank)

        print(f"\nQuestion: {query}")
        print(f"Expected source: {expected_source}")
        print(f"Retrieved sources: {retrieved_top_k}")
        print(f"Precision@{TOP_K}: {precision:.4f}")
        print(f"Recall@{TOP_K}: {recall:.4f}")
        print(f"Reciprocal Rank: {reciprocal_rank:.4f}")

    print("\n========== FINAL EVALUATION REPORT ==========")

    print(
        f"Average Precision@{TOP_K}: "
        f"{sum(precision_scores) / len(precision_scores):.4f}"
    )

    print(
        f"Average Recall@{TOP_K}: "
        f"{sum(recall_scores) / len(recall_scores):.4f}"
    )

    print(
        f"Mean Reciprocal Rank: "
        f"{sum(reciprocal_ranks) / len(reciprocal_ranks):.4f}"
    )

    print(f"Total questions evaluated: {len(questions)}")


if __name__ == "__main__":
    evaluate_retrieval()
