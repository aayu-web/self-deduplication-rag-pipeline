
from itertools import combinations
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.duplicate_detector import load_documents
from src.hash_utils import generate_hash


SIMILARITY_THRESHOLD = 0.25


def detect_near_duplicates():

    documents = load_documents()

    filenames = []
    document_texts = []

    for filename, pages in documents.items():

        pages.sort(key=lambda page: page["page_number"])

        full_text = " ".join(
            page["cleaned_text"] for page in pages
        )

        filenames.append(filename)
        document_texts.append(full_text)

    if len(document_texts) < 2:
        print("Not enough documents to compare.")
        return []

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    tfidf_matrix = vectorizer.fit_transform(document_texts)

    similarity_matrix = cosine_similarity(tfidf_matrix)

    near_duplicates = []

    print("\n========== NEAR DUPLICATE DETECTION ==========")

    for i, j in combinations(range(len(filenames)), 2):

        hash1 = generate_hash(document_texts[i])
        hash2 = generate_hash(document_texts[j])

        if hash1 == hash2:
            continue

        similarity_score = similarity_matrix[i][j]

        print(
            f"\nComparing: {filenames[i]} vs {filenames[j]}"
        )

        print(f"Similarity: {similarity_score:.4f}")

        if similarity_score >= SIMILARITY_THRESHOLD:

            near_duplicates.append({
                "document_1": filenames[i],
                "document_2": filenames[j],
                "similarity": round(float(similarity_score), 4)
            })

    print("\n========== NEAR DUPLICATE REPORT ==========")

    print(f"Threshold: {SIMILARITY_THRESHOLD}")
    print(f"Near duplicate pairs: {len(near_duplicates)}")

    for pair in near_duplicates:

        print(f"\nDocument 1: {pair['document_1']}")
        print(f"Document 2: {pair['document_2']}")
        print(f"Similarity: {pair['similarity']}")

    return near_duplicates


if __name__ == "__main__":
    detect_near_duplicates()
