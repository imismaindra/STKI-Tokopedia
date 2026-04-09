import os

from preprocessing.cleaner import clean_documents
from preprocessing.loader import load_documents
from preprocessing.stemmer import stem_documents
from preprocessing.stopword import remove_stopwords_documents
from preprocessing.tokenizer import tokenize_documents

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "docs", "tokopedia_product_reviews_2025.csv")

docs = load_documents(DATASET_PATH)
print(f"Jumlah review: {len(docs)}")

docs_clean = clean_documents(docs)
docs_tokens = tokenize_documents(docs_clean)
docs_filtered = remove_stopwords_documents(docs_tokens)
docs_stemmed = stem_documents(docs_filtered)

for doc_id in docs_stemmed.keys():
    print(f"\n{'=' * 50}")
    print(f"Review ID: {doc_id}")
    print(f"Original : {docs[doc_id][:200]}")
    print(f"Tokens   : {docs_tokens[doc_id][:20]}")
    print(f"Filtered : {docs_filtered[doc_id][:20]}")
    print(f"Stemmed  : {docs_stemmed[doc_id][:20]}")