from src.hash_utils import generate_hash 
from src.text_processor import clean_text

text1 = "Artificial Intelligence is powerfull"
text2 = " artificial intelligence is powerfull "
text3 = "Machine learning is powerful "

cleaned1 = clean_text(text1)
cleaned2=clean_text(text2)
cleaned3=clean_text(text3)

hash1 = generate_hash(cleaned1)
hash2 = generate_hash(cleaned2)
hash3 = generate_hash(cleaned3)

print("Hash 1:", hash1)
print("Hash 2:", hash2)
print("Hash 3:", hash3)

print("\nHash 1 == Hash 2:", hash1 == hash2)
print("Hash 1 == Hash 3:", hash1 == hash3)
