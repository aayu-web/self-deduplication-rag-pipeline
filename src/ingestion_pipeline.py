
import json
from pathlib import Path

from src.document_loader import load_document
from src.text_processor import clean_text


BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

SUPPORTED_FORMATS = {".txt", ".pdf", ".docx"}


def run_ingestion():

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    output_file = PROCESSED_DIR / "documents.jsonl"

    total_files = 0
    total_pages = 0

    with open(output_file, "w", encoding="utf-8") as output:

        for file_path in sorted(RAW_DIR.iterdir()):

            if file_path.suffix.lower() not in SUPPORTED_FORMATS:
                continue

            print(f"\nProcessing: {file_path.name}")

            pages = load_document(file_path)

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

                output.write(json.dumps(record, ensure_ascii=False) + "\n")

                total_pages += 1

            total_files += 1
            print(f"Loaded {len(pages)} pages")

    print("\n========== INGESTION SUMMARY ==========")
    print(f"Total files processed: {total_files}")
    print(f"Total pages processed: {total_pages}")
    print(f"Output saved to: {output_file}")


if __name__ == "__main__":
    run_ingestion()
