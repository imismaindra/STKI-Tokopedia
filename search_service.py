import os
import html
import time
from preprocessing.cleaner import clean_documents, normalize_documents
from preprocessing.extraction import (
    extract_tfidf_documents,
    query_to_tfidf_vector,
)
from preprocessing.loader import load_review_records
from preprocessing.stemmer import stem_documents
from preprocessing.stopword import remove_stopwords_documents
from preprocessing.tokenizer import tokenize_documents

class SearchEngine:
    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        self.records = []
        self.documents = {}
        self.stemmed_documents = {}
        self.tfidf_vocabulary = []
        self.idf_values = {}
        self.tfidf_vectors = {}
        self.is_initialized = False

    def initialize(self, limit=None):
        """Warm up the engine by preprocessing all documents."""
        print(f"Initializing Search Engine with dataset: {self.dataset_path}")
        start_time = time.time()
        
        # Load records
        self.records = load_review_records(self.dataset_path)
        if limit:
            self.records = self.records[:limit]
            
        # Map review_id to review_text
        self.documents = {record["review_id"]: record["review_text"] for record in self.records}
        
        # Pipeline: Clean -> Normalize -> Tokenize -> Filter -> Stem
        print("Preprocessing documents...")
        cleaned = clean_documents(self.documents)
        normalized = normalize_documents(cleaned)
        tokenized = tokenize_documents(normalized)
        filtered = remove_stopwords_documents(tokenized)
        self.stemmed_documents = stem_documents(filtered)
        
        # Extract TF-IDF
        print("Extracting TF-IDF features...")
        self.tfidf_vocabulary, self.idf_values, self.tfidf_vectors = extract_tfidf_documents(self.stemmed_documents)
        
        self.is_initialized = True
        end_time = time.time()
        print(f"Initialization complete in {end_time - start_time:.2f} seconds.")

    def cosine_similarity(self, vector_a, vector_b):
        dot_product = sum(value_a * value_b for value_a, value_b in zip(vector_a, vector_b))
        magnitude_a = sum(value * value for value in vector_a) ** 0.5
        magnitude_b = sum(value * value for value in vector_b) ** 0.5

        if magnitude_a == 0 or magnitude_b == 0:
            return 0.0

        return dot_product / (magnitude_a * magnitude_b)

    def make_snippet(self, text, query, length=180):
        if not text:
            return ""

        lowered = text.lower()
        terms = [term.strip().lower() for term in query.split() if term.strip()]

        if not terms:
            return text[:length] + ("..." if len(text) > length else "")

        positions = [lowered.find(term) for term in terms if lowered.find(term) != -1]
        if not positions:
            # Fallback to standard truncation if no exact match found in original text
            return text[:length] + ("..." if len(text) > length else "")

        start = max(min(positions) - 40, 0)
        end = min(start + length, len(text))
        snippet = text[start:end].strip()

        if start > 0:
            snippet = "..." + snippet
        if end < len(text):
            snippet += "..."

        return snippet

    def search(self, query, top_k=10):
        if not self.is_initialized:
            raise Exception("SearchEngine not initialized. Call initialize() first.")
        
        start_time = time.time()
        
        results = []
        query_tfidf_vector = query_to_tfidf_vector(query, self.tfidf_vocabulary, self.idf_values)
        for record in self.records:
            review_id = record["review_id"]
            doc_vector = self.tfidf_vectors.get(review_id, [])
            score = self.cosine_similarity(query_tfidf_vector, doc_vector)
            
            if score > 0:
                results.append({
                    "product_name": record.get("product_name", "Produk Tanpa Nama"),
                    "review_id": review_id,
                    "review_text": record.get("review_text", ""),
                    "rating": record.get("rating", "-"),
                    "sentiment": record.get("sentiment_label", "-"),
                    "review_date": record.get("review_date", "-"),
                    "product_url": record.get("product_url", "#"),
                    "product_variant": record.get("product_variant", ""),
                    "reviewer_name": record.get("reviewer_name", ""),
                    "score": score,
                    "snippet": self.make_snippet(record.get("review_text", ""), query)
                })
        
        # Sort by score descending
        results.sort(key=lambda x: x["score"], reverse=True)
        
        end_time = time.time()
        search_time = end_time - start_time
        
        return results[:top_k], len(results), search_time
