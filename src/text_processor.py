import re 
import unicodedata

def clean_text(text:str) -> str:
    text = unicodedata.normalize("NFKC",text)

    text = text.lower()

    text = re.sub(r"\s+", " ", text)

    text = text.strip()
    return text 