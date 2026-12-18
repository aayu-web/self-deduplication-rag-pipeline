
import json
from pathlib import Path
from collections import defaultdict

from src.hash_utils import generate_hash


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "processed" / "documents.jsonl"


def load_documents():

    documents = defaultdict(list)

    with open(INPUT_FILE, "r", encoding="utf-8") as file:

        for line in file:
            record = json.loads(line)

            documents[record["source_file"]].append(record)

    return documents


def detect_duplicates():

    documents = load_documents()

    hash_groups = defaultdict(list)

    for filename, pages in documents.items():

        pages.sort(key=lambda page: page["page_number"])

        full_text = "\n".join(
            page["cleaned_text"] for page in pages
        )

        document_hash = generate_hash(full_text)

        hash_groups[document_hash].append(filename)

    unique_documents = []
    duplicate_groups = []

    for document_hash, filenames in hash_groups.items():

        if len(filenames) > 1:

            duplicate_groups.append({
                "hash": document_hash,
                "original": filenames[0],
                "duplicates": filenames[1:]
            })

        else:
            unique_documents.append(filenames[0])

    print("\n========== DUPLICATE DETECTION REPORT ==========")

    print(f"\nTotal documents: {len(documents)}")
    print(f"Unique documents: {len(unique_documents)}")
    print(f"Duplicate groups: {len(duplicate_groups)}")

    print("\nUnique Documents:")

    for filename in unique_documents:
        print(f"  - {filename}")

    print("\nDuplicate Groups:")

    for group in duplicate_groups:

        print(f"\nOriginal: {group['original']}")
        print("Duplicates:")

        for duplicate in group["duplicates"]:
            print(f"  - {duplicate}")

        print(f"SHA-256: {group['hash']}")

    return {
        "total_documents": len(documents),
        "unique_documents": unique_documents,
        "duplicate_groups": duplicate_groups
    }


if __name__ == "__main__":
    detect_duplicates()
