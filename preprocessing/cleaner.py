import html
import re
import string

def clean_text(text):
    text = html.unescape(text)
    text = text.lower()

    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def clean_documents(documents):
    return {filename: clean_text(content) for filename, content in documents.items()}