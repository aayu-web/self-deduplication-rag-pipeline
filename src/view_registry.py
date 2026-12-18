
import sqlite3

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "processed" / "duplicate_registry.db"

connection = sqlite3.connect(DB_PATH)

cursor = connection.cursor()

cursor.execute("""
    SELECT
        source_file,
        status,
        duplicate_of,
        tfidf_similarity,
        semantic_similarity,
        detection_method
    FROM documents
    ORDER BY id
""")

rows = cursor.fetchall()

print("\n========== UNIFIED DUPLICATE REGISTRY ==========\n")

for row in rows:

    print("Document:", row[0])
    print("Status:", row[1])
    print("Duplicate of:", row[2])
    print("TF-IDF:", row[3])
    print("Semantic similarity:", row[4])
    print("Detection method:", row[5])

    print("-" * 50)

connection.close()
