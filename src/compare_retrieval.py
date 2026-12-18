
import json
import time
from pathlib import Path

from sentence_transformers import SentenceTransformer

from src.baseline_vector_store import get_collection as get_baseline_collection
from src.vector_store import get_collection as get_deduplicated_collection
from src.vector_store import MODEL_NAME

BASE_DIR = Path(__file__).resolve().parent.parent
EVALUATION_FILE = BASE_DIR / "data" / "evaluation_questions.json"

TOP_K = 3


def load_questions():
    with open(EVALUATION_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def evaluate_collection(collection, questions, model):
    precision_scores = []
    recall_scores = []
    reciprocal_ranks = []
    retrieval_times = []

    for item in questions:
        query = item["question"]
        expected_source = item["expected_source"]

        query_embedding = model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        start_time = time.perf_counter()

        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(TOP_K, collection.count()),
            include=["metadatas", "distances"]
        )

        retrieval_time = time.perf_counter() - start_time
        retrieval_times.append(retrieval_time)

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

    return {
        "precision": sum(precision_scores) / len(precision_scores),
        "recall": sum(recall_scores) / len(recall_scores),
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "retrieval_time": sum(retrieval_times) / len(retrieval_times)
    }


def main():
    questions = load_questions()

    baseline_collection = get_baseline_collection()
    deduplicated_collection = get_deduplicated_collection()

    if baseline_collection.count() == 0:
        print("Baseline collection is empty.")
        return

    if deduplicated_collection.count() == 0:
        print("Deduplicated collection is empty.")
        return

    print("Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    print("\nEvaluating baseline collection...")
    baseline_results = evaluate_collection(
        baseline_collection, questions, model
    )

    print("\nEvaluating deduplicated collection...")
    deduplicated_results = evaluate_collection(
        deduplicated_collection, questions, model
    )

    print("\n========== BEFORE VS AFTER DEDUPLICATION ==========")

    print(
        f"{'Metric':<25}"
        f"{'Baseline':<18}"
        f"{'Deduplicated':<18}"
    )

    metrics = [
        ("Precision@3", "precision"),
        ("Recall@3", "recall"),
        ("MRR", "mrr"),
        ("Avg retrieval time (s)", "retrieval_time")
    ]

    for label, key in metrics:
        print(
            f"{label:<25}"
            f"{baseline_results[key]:<18.4f}"
            f"{deduplicated_results[key]:<18.4f}"
        )

    print("\n========== COLLECTION STATISTICS ==========")
    print(f"Baseline chunks: {baseline_collection.count()}")
    print(f"Deduplicated chunks: {deduplicated_collection.count()}")


if __name__ == "__main__":
    main()
