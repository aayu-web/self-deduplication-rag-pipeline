
from itertools import combinations

from sentence_transformers import SentenceTransformer

from src.duplicate_detector import load_documents
from src.hash_utils import generate_hash


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SIMILARITY_THRESHOLD = 0.70


def detect_semantic_duplicates():

    documents = load_documents()

    unique_documents = {}
    seen_hashes = set()

    for filename, pages in documents.items():

        pages.sort(key=lambda page: page["page_number"])

        full_text = " ".join(
            page["cleaned_text"] for page in pages
        )

        document_hash = generate_hash(full_text)

        if document_hash in seen_hashes:
            continue

        seen_hashes.add(document_hash)

        unique_documents[filename] = full_text

    filenames = list(unique_documents.keys())
    texts = list(unique_documents.values())

    if len(texts) < 2:
        print("Not enough unique documents to compare.")
        return []

    print("\nLoading Sentence Transformer model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Generating document embeddings...")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    similarity_matrix = embeddings @ embeddings.T

    semantic_duplicates = []

    print("\n========== SEMANTIC SIMILARITY RESULTS ==========")

    for i, j in combinations(range(len(filenames)), 2):

        score = float(similarity_matrix[i][j])

        print(f"\nComparing: {filenames[i]} vs {filenames[j]}")
        print(f"Semantic similarity: {score:.4f}")

        if score >= SIMILARITY_THRESHOLD:

            semantic_duplicates.append({
                "document_1": filenames[i],
                "document_2": filenames[j],
                "similarity": round(score, 4)
            })

    print("\n========== SEMANTIC DUPLICATE REPORT ==========")

    print(f"Threshold: {SIMILARITY_THRESHOLD}")
    print(f"Unique documents compared: {len(filenames)}")
    print(f"Semantic duplicate pairs: {len(semantic_duplicates)}")

    for pair in semantic_duplicates:

        print(f"\nDocument 1: {pair['document_1']}")
        print(f"Document 2: {pair['document_2']}")
        print(f"Similarity: {pair['similarity']}")

    return semantic_duplicates


if __name__ == "__main__":
    detect_semantic_duplicates()
