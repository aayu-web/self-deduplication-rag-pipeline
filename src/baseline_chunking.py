
import json
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "documents.jsonl"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "baseline_chunks.jsonl"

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


def load_documents():
    documents = defaultdict(list)

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            documents[record["source_file"]].append(record)

    return documents


def create_baseline_chunks():
    documents = load_documents()
    all_chunks = []

    for filename, pages in documents.items():
        pages.sort(key=lambda page: page["page_number"])

        full_text = " ".join(
            page["cleaned_text"] for page in pages
        )

        chunks = split_text(full_text)

        for index, chunk in enumerate(chunks):
            all_chunks.append({
                "chunk_id": f"{filename}_{index}",
                "source_file": filename,
                "chunk_index": index,
                "text": chunk
            })

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        for chunk in all_chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print("\n========== BASELINE CHUNKING REPORT ==========")
    print(f"Original documents: {len(documents)}")
    print(f"Total baseline chunks: {len(all_chunks)}")
    print(f"Chunk size: {CHUNK_SIZE}")
    print(f"Chunk overlap: {CHUNK_OVERLAP}")
    print(f"Output file: {OUTPUT_FILE}")

    print("\nChunks per document:")

    for filename in documents:
        count = sum(
            1 for chunk in all_chunks
            if chunk["source_file"] == filename
        )
        print(f"{filename}: {count}")


if __name__ == "__main__":
    create_baseline_chunks()
