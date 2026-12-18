
import sqlite3
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "processed" / "duplicate_registry.db"


def load_pending_reviews():

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            source_file,
            duplicate_of,
            tfidf_similarity,
            semantic_similarity
        FROM documents
        WHERE status = 'near_duplicate'
        AND review_decision IS NULL
        ORDER BY source_file
    """)

    documents = cursor.fetchall()
    connection.close()

    return documents


def save_review(filename, decision, notes):

    connection = sqlite3.connect(DB_PATH)

    connection.execute("""
        UPDATE documents
        SET
            review_decision = ?,
            reviewed_at = CURRENT_TIMESTAMP,
            review_notes = ?
        WHERE source_file = ?
    """, (decision, notes, filename))

    connection.commit()
    connection.close()


def review_documents():

    documents = load_pending_reviews()

    print("\n========== DOCUMENT REVIEW SYSTEM ==========")

    if not documents:
        print("No documents are currently waiting for review.")
        return

    print(f"Pending documents: {len(documents)}")

    approved_count = 0
    rejected_count = 0

    for index, document in enumerate(documents, start=1):

        filename = document["source_file"]
        duplicate_of = document["duplicate_of"]

        print("\n----------------------------------------")
        print(f"Document {index}/{len(documents)}")
        print(f"Filename: {filename}")
        print(f"Similar to: {duplicate_of}")
        print(f"TF-IDF similarity: {document['tfidf_similarity']}")
        print(f"Semantic similarity: {document['semantic_similarity']}")

        print("\nChoose an action:")
        print("A - Approve document")
        print("R - Reject document")
        print("S - Skip document")
        print("Q - Quit review")

        choice = input("\nYour choice: ").strip().lower()

        if choice == "q":
            print("\nReview session ended.")
            break

        elif choice == "s":
            print("Skipped.")
            continue

        elif choice not in ("a", "r"):
            print("Invalid choice. Document skipped.")
            continue

        decision = "approved" if choice == "a" else "rejected"

        notes = input("Optional review notes: ").strip()

        save_review(filename, decision, notes)

        if decision == "approved":
            approved_count += 1
        else:
            rejected_count += 1

        print(f"Saved decision: {decision}")

    print("\n========== REVIEW SUMMARY ==========")
    print(f"Approved in this session: {approved_count}")
    print(f"Rejected in this session: {rejected_count}")


if __name__ == "__main__":
    review_documents()
