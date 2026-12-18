
import json
import sqlite3
from pathlib import Path
from collections import defaultdict


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "documents.jsonl"
DB_PATH = BASE_DIR / "data" / "processed" / "duplicate_registry.db"

OUTPUT_DIR = BASE_DIR / "data" / "filtered"

APPROVED_FILE = OUTPUT_DIR / "approved_documents.jsonl"
REJECTED_FILE = OUTPUT_DIR / "rejected_documents.jsonl"
REVIEW_FILE = OUTPUT_DIR / "review_documents.jsonl"


def load_registry():

    connection = sqlite3.connect(DB_PATH)

    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            source_file,
            status,
            duplicate_of,
            similarity_score,
            detection_method,
            review_decision
        FROM documents
    """)

    registry = {}

    for row in cursor.fetchall():

        registry[row[0]] = {
            "status": row[1],
            "duplicate_of": row[2],
            "similarity_score": row[3],
            "detection_method": row[4],
            "review_decision": row[5]
        }

    connection.close()

    return registry


def load_processed_documents():

    documents = defaultdict(list)

    with open(INPUT_FILE, "r", encoding="utf-8") as file:

        for line in file:

            record = json.loads(line)

            documents[record["source_file"]].append(record)

    return documents


def write_documents(output_file, documents):

    with open(output_file, "w", encoding="utf-8") as file:

        for records in documents.values():

            for record in records:

                file.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )


def filter_documents():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    registry = load_registry()
    documents = load_processed_documents()

    approved = {}
    rejected = {}
    review = {}

    for filename, records in documents.items():

        if filename not in registry:
            raise ValueError(
                f"{filename} is missing from the duplicate registry."
            )

        classification = registry[filename]

        status = classification["status"]
        decision = classification["review_decision"]

        if status == "unique":

            approved[filename] = records

        elif status == "exact_duplicate":

            rejected[filename] = records

        elif status == "near_duplicate":

            if decision == "approved":
                approved[filename] = records

            elif decision == "rejected":
                rejected[filename] = records

            else:
                review[filename] = records

        else:

            raise ValueError(
                f"Unknown classification for {filename}: {status}"
            )

    write_documents(APPROVED_FILE, approved)
    write_documents(REJECTED_FILE, rejected)
    write_documents(REVIEW_FILE, review)

    print("\n========== DOCUMENT FILTERING REPORT ==========")

    print(f"Total documents: {len(documents)}")
    print(f"Approved documents: {len(approved)}")
    print(f"Rejected documents: {len(rejected)}")
    print(f"Documents for review: {len(review)}")

    print("\nApproved:")
    for filename in approved:
        print(f"  - {filename}")

    print("\nRejected:")
    for filename in rejected:
        print(f"  - {filename}")

    print("\nFor Manual Review:")
    for filename in review:
        print(f"  - {filename}")

    print("\nOutput files created:")
    print(APPROVED_FILE)
    print(REJECTED_FILE)
    print(REVIEW_FILE)


if __name__ == "__main__":
    filter_documents()
