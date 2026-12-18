
import sqlite3
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

from src.duplicate_detector import load_documents
from src.hash_utils import generate_hash


BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "processed" / "duplicate_registry.db"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TFIDF_THRESHOLD = 0.25
SEMANTIC_THRESHOLD = 0.70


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

    columns = {
        row[1] for row in
        connection.execute("PRAGMA table_info(documents)").fetchall()
    }

    new_columns = {
        "tfidf_similarity": "REAL",
        "semantic_similarity": "REAL",
        "detection_method": "TEXT",
        "review_decision": "TEXT",
        "reviewed_at": "TIMESTAMP",
        "review_notes": "TEXT"
    }

    for column, data_type in new_columns.items():

        if column not in columns:
            connection.execute(
                f"ALTER TABLE documents ADD COLUMN {column} {data_type}"
            )

    connection.commit()

    return connection



def prepare_documents():

    raw_documents = load_documents()

    document_data = {}

    for filename, pages in raw_documents.items():

        pages.sort(key=lambda page: page["page_number"])

        full_text = " ".join(
            page["cleaned_text"] for page in pages
        )

        if not full_text.strip():
            continue

        document_data[filename] = {
            "text": full_text,
            "hash": generate_hash(full_text)
        }

    return document_data


def detect_duplicates():

    document_data = prepare_documents()

    if not document_data:
        print("No documents available.")
        return

    records = {}
    hash_groups = {}

    for filename, data in document_data.items():

        document_hash = data["hash"]

        hash_groups.setdefault(document_hash, []).append(filename)

    canonical_documents = []

    for filenames in hash_groups.values():

        original = filenames[0]

        canonical_documents.append(original)

        records[original] = {
            "status": "unique",
            "duplicate_of": None,
            "similarity": None,
            "tfidf": None,
            "semantic": None,
            "method": None
        }

        for duplicate in filenames[1:]:

            records[duplicate] = {
                "status": "exact_duplicate",
                "duplicate_of": original,
                "similarity": 1.0,
                "tfidf": None,
                "semantic": None,
                "method": "SHA-256"
            }

    if len(canonical_documents) > 1:

        filenames = canonical_documents

        texts = [
            document_data[name]["text"]
            for name in filenames
        ]

        print("\nGenerating TF-IDF vectors...")

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        tfidf_matrix = vectorizer.fit_transform(texts)

        tfidf_matrix_similarity = cosine_similarity(tfidf_matrix)

        print("\nLoading semantic model...")

        model = SentenceTransformer(MODEL_NAME)

        print("\nGenerating semantic embeddings...")

        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        semantic_matrix = embeddings @ embeddings.T

        accepted_documents = []

        for i, filename in enumerate(filenames):

            best_match = None
            best_tfidf = 0.0
            best_semantic = 0.0
            best_method = None
            best_score = -1.0

            for previous_index in accepted_documents:

                tfidf_score = float(
                    tfidf_matrix_similarity[i][previous_index]
                )

                semantic_score = float(
                    semantic_matrix[i][previous_index]
                )

                lexical_match = tfidf_score >= TFIDF_THRESHOLD
                semantic_match = semantic_score >= SEMANTIC_THRESHOLD

                if not (lexical_match or semantic_match):
                    continue

                if lexical_match and semantic_match:
                    method = "TF-IDF + MiniLM"
                elif lexical_match:
                    method = "TF-IDF"
                else:
                    method = "MiniLM"

                score = max(
                    tfidf_score if lexical_match else 0,
                    semantic_score if semantic_match else 0
                )

                if score > best_score:

                    best_score = score
                    best_match = filenames[previous_index]
                    best_tfidf = tfidf_score
                    best_semantic = semantic_score
                    best_method = method

            if best_match:

                records[filename] = {
                    "status": "near_duplicate",
                    "duplicate_of": best_match,
                    "similarity": best_score,
                    "tfidf": best_tfidf,
                    "semantic": best_semantic,
                    "method": best_method
                }

            else:
                accepted_documents.append(i)

    connection = initialize_database()

    try:

        for filename, data in records.items():

            connection.execute("""
                INSERT INTO documents (
                    source_file,
                    content_hash,
                    status,
                    duplicate_of,
                    similarity_score,
                    tfidf_similarity,
                    semantic_similarity,
                    detection_method,
                    processed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)

                ON CONFLICT(source_file)
                DO UPDATE SET
                    content_hash = excluded.content_hash,
                    status = excluded.status,
                    duplicate_of = excluded.duplicate_of,
                    similarity_score = excluded.similarity_score,
                    tfidf_similarity = excluded.tfidf_similarity,
                    semantic_similarity = excluded.semantic_similarity,
                    detection_method = excluded.detection_method,
                    processed_at = CURRENT_TIMESTAMP
            """, (
                filename,
                document_data[filename]["hash"],
                data["status"],
                data["duplicate_of"],
                data["similarity"],
                data["tfidf"],
                data["semantic"],
                data["method"]
            ))

        connection.commit()

    finally:
        connection.close()

    print("\n========== UNIFIED DETECTION REPORT ==========")

    print(f"Total documents: {len(records)}")

    for status in [
        "unique",
        "exact_duplicate",
        "near_duplicate"
    ]:

        count = sum(
            1 for record in records.values()
            if record["status"] == status
        )

        print(f"{status}: {count}")

    print("\nDetailed Results:")

    for filename, data in records.items():

        print(f"\nDocument: {filename}")
        print(f"Status: {data['status']}")
        print(f"Duplicate of: {data['duplicate_of']}")
        print(f"Detection method: {data['method']}")
        print(f"TF-IDF score: {data['tfidf']}")
        print(f"Semantic score: {data['semantic']}")

    print(f"\nRegistry updated: {DB_PATH}")


if __name__ == "__main__":
    detect_duplicates()
