
from pathlib import Path
from src.document_loader import load_document

data_dir = Path("data/raw")

for file_path in data_dir.iterdir():

    if file_path.suffix.lower() in [".txt", ".pdf", ".docx"]:

        pages = load_document(file_path)

        print("\nFILE:", file_path.name)
        print("PAGES:", len(pages))

        for page in pages:
            print("PAGE:", page["page_number"])
            print("TEXT:", page["text"][:200])
