
import sqlite3
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.duplicate_detector import load_documents
from src.hash_utils import generate_hash


BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "processed" / "duplicate_registry.db"

SIMILARITY_THRESHOLD = 0.25


def initialize_database():

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DB_PATH)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_file TEXT UNIQUE NOT NULL,
            content_hash TEXT NOT NULL,
            status TEXT NOT NULL,
            duplicate_of TEXT,
            similarity_score REAL,
            processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    connection.commit()

    return connection


def build_registry():

    documents = load_documents()

    if not documents:
        print("No documents found.")
        return

    document_data = {}

    for filename, pages in documents.items():

        pages.sort(key=lambda page: page["page_number"])

        full_text = "\n".join(
            page["cleaned_text"] for page in pages
        )

        document_data[filename] = {
            "text": full_text,
            "hash": generate_hash(full_text)
        }

    hash_groups = {}

    for filename, data in document_data.items():

        document_hash = data["hash"]

        if document_hash not in hash_groups:
            hash_groups[document_hash] = []

        hash_groups[document_hash].append(filename)

    records = {}

    unique_representatives = []

    for filenames in hash_groups.values():

        original = filenames[0]

        records[original] = {
            "hash": document_data[original]["hash"],
            "status": "unique",
            "duplicate_of": None,
            "similarity": None
        }

        unique_representatives.append(original)

        for duplicate in filenames[1:]:

            records[duplicate] = {
                "hash": document_data[duplicate]["hash"],
                "status": "exact_duplicate",
                "duplicate_of": original,
                "similarity": 1.0
            }

    if len(unique_representatives) > 1:

        texts = [
            document_data[name]["text"]
            for name in unique_representatives
        ]

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        tfidf_matrix = vectorizer.fit_transform(texts)

        similarity_matrix = cosine_similarity(tfidf_matrix)

        canonical_documents = []

        for i, filename in enumerate(unique_representatives):

            best_match = None
            best_score = 0.0

            for previous_index in canonical_documents:

                score = float(similarity_matrix[i][previous_index])

                if score >= SIMILARITY_THRESHOLD and score > best_score:
                    best_score = score
                    best_match = unique_representatives[previous_index]

            if best_match:

                records[filename] = {
                    "hash": document_data[filename]["hash"],
                    "status": "near_duplicate",
                    "duplicate_of": best_match,
                    "similarity": round(best_score, 4)
                }

            else:
                canonical_documents.append(i)

    connection = initialize_database()

    try:

        for filename, data in records.items():

            connection.execute("""
                INSERT INTO documents (
                    source_file,
                    content_hash,
                    status,
                    duplicate_of,
                    similarity_score
                )
                VALUES (?, ?, ?, ?, ?)

                ON CONFLICT(source_file)
                DO UPDATE SET
                    content_hash = excluded.content_hash,
                    status = excluded.status,
                    duplicate_of = excluded.duplicate_of,
                    similarity_score = excluded.similarity_score,
                    processed_at = CURRENT_TIMESTAMP
            """, (
                filename,
                data["hash"],
                data["status"],
                data["duplicate_of"],
                data["similarity"]
            ))

        connection.commit()

    finally:
        connection.close()

    print("\n========== REGISTRY SUMMARY ==========")

    print(f"Total documents: {len(records)}")

    for status in ["unique", "exact_duplicate", "near_duplicate"]:

        count = sum(
            1 for record in records.values()
            if record["status"] == status
        )

        print(f"{status}: {count}")

    print(f"\nDatabase saved at: {DB_PATH}")


if __name__ == "__main__":
    build_registry()
