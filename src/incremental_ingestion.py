
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from src.document_loader import load_document
from src.text_processor import clean_text
from src.hash_utils import generate_hash


BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
INPUT_FILE = PROCESSED_DIR / "documents.jsonl"

SUPPORTED_FORMATS = {".txt", ".pdf", ".docx"}


def load_existing_documents():
    documents = defaultdict(list)

    if not INPUT_FILE.exists():
        return documents

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            documents[record["source_file"]].append(record)

    return documents


def process_new_documents():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    existing_documents = load_existing_documents()
    existing_filenames = set(existing_documents.keys())

    existing_hashes = {}

    for filename, records in existing_documents.items():
        full_text = " ".join(
            record["cleaned_text"] for record in records
        )
        existing_hashes[generate_hash(full_text)] = filename

    new_files = 0
    new_pages = 0

    with open(INPUT_FILE, "a", encoding="utf-8") as output:

        for file_path in sorted(RAW_DIR.iterdir()):

            if file_path.suffix.lower() not in SUPPORTED_FORMATS:
                continue

            if file_path.name in existing_filenames:
                print(f"\nSkipping already processed file: {file_path.name}")
                continue

            print(f"\nProcessing new document: {file_path.name}")

            pages = load_document(file_path)
            new_records = []

            for page in pages:
                original_text = page["text"]
                cleaned_text = clean_text(original_text)

                if not cleaned_text:
                    continue

                record = {
                    "source_file": file_path.name,
                    "page_number": page["page_number"],
                    "original_text": original_text,
                    "cleaned_text": cleaned_text,
                    "character_count": len(cleaned_text)
                }

                new_records.append(record)

            if not new_records:
                print("No usable text found. Skipping document.")
                continue

            full_text = " ".join(
                record["cleaned_text"] for record in new_records
            )

            content_hash = generate_hash(full_text)

            print(f"Content hash: {content_hash}")

            if content_hash in existing_hashes:
                print(
                    "Exact content match found with: "
                    f"{existing_hashes[content_hash]}"
                )
                print("The duplicate will be classified by the detector.")

            for record in new_records:
                output.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )

            existing_filenames.add(file_path.name)
            existing_hashes[content_hash] = file_path.name

            new_files += 1
            new_pages += len(new_records)

            print(f"Added {len(new_records)} pages.")

    print("\n========== INCREMENTAL INGESTION SUMMARY ==========")
    print(f"New files processed: {new_files}")
    print(f"New pages added: {new_pages}")

    return new_files


def run_module(module_name):
    subprocess.run(
        [sys.executable, "-m", module_name],
        cwd=BASE_DIR,
        check=True
    )


def run_incremental_pipeline():
    new_files = process_new_documents()

    if new_files == 0:
        print("\nNo new documents found. Nothing to update.")
        return

    print("\nUpdating duplicate registry...")
    run_module("src.unified_duplicate_detector")

    print("\nUpdating document filtering...")
    run_module("src.document_filter")

    print("\nIncremental ingestion completed successfully.")


if __name__ == "__main__":
    run_incremental_pipeline()
