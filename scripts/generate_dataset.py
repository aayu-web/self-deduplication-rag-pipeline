
from pathlib import Path
from docx import Document

RAW_DATA_DIR = Path("data/raw")


def create_synthetic_dataset():

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    original_text = """
    Artificial Intelligence is a field of computer science focused on
    building systems that perform tasks commonly associated with human
    intelligence. These tasks include reasoning, learning, perception,
    language understanding, and decision making.

    Machine Learning is a subset of Artificial Intelligence that enables
    systems to learn patterns from data instead of relying only on
    explicitly written rules.

    Deep Learning is a further subset of Machine Learning that uses
    neural networks with multiple layers to learn complex representations.
    """

    near_duplicate_text = """
    Artificial Intelligence is an area of computing concerned with
    creating systems capable of activities usually requiring human
    intelligence. Examples include learning, reasoning, understanding
    language, perception, and making decisions.

    Machine Learning is one part of AI. It allows computer systems to
    discover patterns in data rather than depending entirely on
    hand-coded instructions.

    Deep Learning is a Machine Learning approach that uses neural
    networks containing several layers to model complicated patterns.
    """

    different_text = """
    Database Management Systems are software systems used to store,
    organize, retrieve, and manage data efficiently.

    Relational databases organize information into tables containing
    rows and columns. SQL is commonly used to query and manipulate
    relational database records.

    Database indexing improves query performance by reducing the
    amount of data that must be scanned.
    """

    (RAW_DATA_DIR / "ai_fundamentals.txt").write_text(
        original_text, encoding="utf-8"
    )

    (RAW_DATA_DIR / "ai_fundamentals_copy.txt").write_text(
        original_text, encoding="utf-8"
    )

    (RAW_DATA_DIR / "ai_fundamentals_rewritten.txt").write_text(
        near_duplicate_text, encoding="utf-8"
    )

    doc = Document()

    doc.add_heading("Introduction to Neural Networks", level=1)

    doc.add_paragraph(
        "A neural network is a computational model inspired by "
        "interconnected biological neurons."
    )

    doc.add_paragraph(
        "It consists of layers of units that transform input data "
        "and learn useful patterns during training."
    )

    doc.add_heading("Training and Generalization", level=2)

    doc.add_paragraph(
        "During training, a neural network adjusts its parameters "
        "to minimize prediction errors. Validation data helps "
        "estimate how well the model performs on unseen examples."
    )

    doc.save(RAW_DATA_DIR / "neural_networks.docx")

    print("Synthetic dataset created successfully!")

    for file in RAW_DATA_DIR.iterdir():
        print(file.name)


if __name__ == "__main__":
    create_synthetic_dataset()
