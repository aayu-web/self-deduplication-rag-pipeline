
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

APPROVED_FILE = BASE_DIR / "data" / "filtered" / "approved_documents.jsonl"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def split_text(text):

    chunks = []

    start = 0

    while start < len(text):

        end = start + CHUNK_SIZE

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


def load_approved_documents():

    documents = {}

    with open(APPROVED_FILE, "r", encoding="utf-8") as file:

        for line in file:

            record = json.loads(line)

            filename = record["source_file"]

            documents.setdefault(filename, []).append(record)

    return documents


def create_chunks():

    documents = load_approved_documents()

    all_chunks = []

    for filename, records in documents.items():

        records.sort(key=lambda record: record["page_number"])

        full_text = " ".join(
            record["cleaned_text"] for record in records
        )

        chunks = split_text(full_text)

        for index, chunk in enumerate(chunks):

            all_chunks.append({
                "chunk_id": f"{filename}_{index}",
                "source_file": filename,
                "chunk_index": index,
                "text": chunk
            })

    print("\n========== CHUNKING REPORT ==========")

    print(f"Approved documents: {len(documents)}")
    print(f"Total chunks created: {len(all_chunks)}")

    for filename in documents:
        count = sum(
            1 for chunk in all_chunks
            if chunk["source_file"] == filename
        )

        print(f"{filename}: {count} chunks")

    return all_chunks


if __name__ == "__main__":
    create_chunks()
