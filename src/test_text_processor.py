from src.text_processor import clean_text

text1 = "Artificial intelligence     is powerful "
text2=" artificial intelligence is powerful"

cleaned1 = clean_text(text1)
cleaned2 = clean_text(text2)

print("cleaned text 1 :", cleaned1)
print("cleaned text 2 :", cleaned2)

print("are they identical ?", cleaned1==cleaned2)