import os
import sys
import heapq
from functools import lru_cache

from flask import Flask, jsonify, render_template, request

from preprocessing.cleaner import clean_documents, clean_text
from preprocessing.extraction import (
    extract_bow_documents,
    extract_tfidf_documents,
    query_to_bow_vector,
    query_to_tfidf_vector,
)
from preprocessing.loader import load_review_records
from preprocessing.stemmer import stem_documents, stem_tokens
from preprocessing.stopword import remove_stopwords, remove_stopwords_documents
from preprocessing.tokenizer import tokenize_documents


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "docs", "tokopedia_product_reviews_2025.csv")

# DEMO_MODE: Set to True untuk limit dokumen (lebih cepat), False untuk semua dokumen
DEMO_MODE = os.getenv("DEMO_MODE", "true").lower() == "true"
DEMO_LIMIT = int(os.getenv("DEMO_LIMIT", "500"))  # Jumlah dokumen untuk demo
SEARCH_TOP_K = int(os.getenv("SEARCH_TOP_K", "10"))
VECTOR_PREVIEW_LIMIT = int(os.getenv("VECTOR_PREVIEW_LIMIT", "120"))
DETAIL_TOP_K = int(os.getenv("DETAIL_TOP_K", "4"))
TOKEN_PREVIEW_LIMIT = int(os.getenv("TOKEN_PREVIEW_LIMIT", "80"))
TEXT_PREVIEW_LIMIT = int(os.getenv("TEXT_PREVIEW_LIMIT", "420"))

app = Flask(__name__)


@lru_cache(maxsize=1)
def get_dataset_document_count():
    """Count dataset rows without running full preprocessing pipeline."""
    try:
        with open(DATASET_PATH, "r", encoding="utf-8", errors="ignore") as csv_file:
            # Subtract one header row, keep non-negative.
            return max(sum(1 for _ in csv_file) - 1, 0)
    except OSError:
        return 0


def cosine_similarity(vector_a, vector_b):
    dot_product = sum(value_a * value_b for value_a, value_b in zip(vector_a, vector_b))
    magnitude_a = sum(value * value for value in vector_a) ** 0.5
    magnitude_b = sum(value * value for value in vector_b) ** 0.5

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


def euclidean_distance(vector_a, vector_b):
    return sum((value_a - value_b) ** 2 for value_a, value_b in zip(vector_a, vector_b)) ** 0.5


def make_snippet(text, query, snippet_length=180):
    if not text:
        return ""

    query_terms = [term for term in clean_text(query).split() if term]
    lower_text = text.lower()

    if not query_terms:
        return text[:snippet_length] + ("..." if len(text) > snippet_length else "")

    positions = [lower_text.find(term) for term in query_terms if lower_text.find(term) != -1]
    if not positions:
        return text[:snippet_length] + ("..." if len(text) > snippet_length else "")

    start = max(min(positions) - 40, 0)
    end = min(start + snippet_length, len(text))
    snippet = text[start:end].strip()

    if start > 0:
        snippet = "..." + snippet
    if end < len(text):
        snippet += "..."

    return snippet


def format_vector(values):
    formatted_values = []
    for value in values:
        if isinstance(value, float):
            formatted_values.append(round(value, 4))
        else:
            formatted_values.append(value)
    return formatted_values


def vector_to_sparse(vector):
    return {index: value for index, value in enumerate(vector) if value}


def sparse_magnitude(sparse_vector):
    return sum(value * value for value in sparse_vector.values()) ** 0.5


def cosine_similarity_sparse(query_sparse, query_magnitude, doc_sparse, doc_magnitude):
    if query_magnitude == 0 or doc_magnitude == 0:
        return 0.0

    dot_product = sum(query_value * doc_sparse.get(index, 0.0) for index, query_value in query_sparse.items())
    return dot_product / (query_magnitude * doc_magnitude)


def preview_vector(values, max_items=VECTOR_PREVIEW_LIMIT):
    if not values:
        return [], 0

    if len(values) <= max_items:
        return format_vector(values), 0

    return format_vector(values[:max_items]), len(values) - max_items


def preview_text(value, max_chars=TEXT_PREVIEW_LIMIT):
    text = (value or "").strip()
    if len(text) <= max_chars:
        return text

    return text[:max_chars].rstrip() + "..."


def preview_list(values, max_items=TOKEN_PREVIEW_LIMIT):
    values = values or []
    if len(values) <= max_items:
        return values, 0

    return values[:max_items], len(values) - max_items


def build_query_analysis(query, search_index):
    cleaned_query = clean_text(query)
    query_tokens = cleaned_query.split() if cleaned_query else []
    filtered_tokens = remove_stopwords(query_tokens)
    stemmed_tokens = stem_tokens(filtered_tokens)

    if query:
        query_bow_vector = query_to_bow_vector(query, search_index["bow_vocabulary"])
        query_tfidf_vector = query_to_tfidf_vector(
            query,
            search_index["tfidf_vocabulary"],
            search_index["idf_values"],
        )
    else:
        query_bow_vector = []
        query_tfidf_vector = []

    return {
        "original": query,
        "cleaned": cleaned_query,
        "tokens": query_tokens,
        "filtered": filtered_tokens,
        "stemmed": stemmed_tokens,
        "bow_vector": format_vector(query_bow_vector),
        "tfidf_vector": format_vector(query_tfidf_vector),
    }


def build_document_payload(search_index, doc_id, query=""):
    raw_text = search_index["raw_documents"].get(doc_id, "")
    record = search_index["records_map"].get(doc_id, {})
    bow_preview, bow_truncated_count = preview_vector(search_index["bow_vectors"].get(doc_id, []))
    tfidf_preview, tfidf_truncated_count = preview_vector(search_index["tfidf_vectors"].get(doc_id, []))
    tokenized_preview, tokenized_truncated_count = preview_list(search_index["tokenized_documents"].get(doc_id, []))
    filtered_preview, filtered_truncated_count = preview_list(search_index["filtered_documents"].get(doc_id, []))
    stemmed_preview, stemmed_truncated_count = preview_list(search_index["stemmed_documents"].get(doc_id, []))
    cleaned_text = search_index["clean_documents"].get(doc_id, "")

    return {
        "doc_id": doc_id,
        "title": record.get("product_name", "Produk Tanpa Nama"),
        "product_url": record.get("product_url", ""),
        "rating": record.get("rating", ""),
        "sentiment": record.get("sentiment_label", ""),
        "review_date": record.get("review_date", ""),
        "original": preview_text(raw_text),
        "cleaned": preview_text(cleaned_text),
        "tokens": tokenized_preview,
        "filtered": filtered_preview,
        "stemmed": stemmed_preview,
        "tokens_truncated": tokenized_truncated_count,
        "filtered_truncated": filtered_truncated_count,
        "stemmed_truncated": stemmed_truncated_count,
        "bow_vector": bow_preview,
        "tfidf_vector": tfidf_preview,
        "bow_vector_truncated": bow_truncated_count,
        "tfidf_vector_truncated": tfidf_truncated_count,
        "snippet": make_snippet(raw_text, query),
    }


@lru_cache(maxsize=1)
def build_search_index():
    print("\n" + "="*60)
    print("[LOADING] Initializing Search Index...")
    print("="*60)
    
    # Load records
    print("[1/7] Membaca dataset...")
    records = load_review_records(DATASET_PATH)
    
    # Apply limit jika demo mode
    if DEMO_MODE:
        records = records[:DEMO_LIMIT]
        print(f"      Mode DEMO: Menggunakan {len(records)} dokumen (dari total dataset)")
    else:
        print(f"      Mode FULL: Menggunakan {len(records)} dokumen")
    
    raw_documents = {record["review_id"]: record["review_text"] for record in records}
    records_map = {record["review_id"]: record for record in records}
    print(f"      Total dokumen: {len(raw_documents)}")
    
    # Clean documents
    print("[2/7] Cleaning documents...")
    clean_documents_map = clean_documents(raw_documents)
    
    # Tokenize
    print("[3/7] Tokenizing documents...")
    tokenized_documents = tokenize_documents(clean_documents_map)
    
    # Filter stopwords
    print("[4/7] Removing stopwords...")
    filtered_documents = remove_stopwords_documents(tokenized_documents)
    
    # Stem
    print("[5/7] Stemming documents...")
    stemmed_documents = stem_documents(filtered_documents)
    
    # Extract BoW
    print("[6/7] Extracting BoW features...")
    bow_vocabulary, bow_vectors = extract_bow_documents(stemmed_documents)
    
    # Extract TF-IDF
    print("[7/7] Extracting TF-IDF features...")
    tfidf_vocabulary, idf_values, tfidf_vectors = extract_tfidf_documents(stemmed_documents)

    # Build sparse vectors to speed up cosine scoring at query time.
    tfidf_sparse_vectors = {}
    tfidf_magnitudes = {}
    for doc_id, vector in tfidf_vectors.items():
        sparse_vector = vector_to_sparse(vector)
        tfidf_sparse_vectors[doc_id] = sparse_vector
        tfidf_magnitudes[doc_id] = sparse_magnitude(sparse_vector)
    
    print(f"\n[SUCCESS] Index ready!")
    print(f"  - Vocabulary size: {len(tfidf_vocabulary)} terms")
    print(f"  - Document count: {len(raw_documents)}")
    print("="*60 + "\n")

    return {
        "records_map": records_map,
        "raw_documents": raw_documents,
        "clean_documents": clean_documents_map,
        "tokenized_documents": tokenized_documents,
        "filtered_documents": filtered_documents,
        "stemmed_documents": stemmed_documents,
        "bow_vocabulary": bow_vocabulary,
        "bow_vectors": bow_vectors,
        "tfidf_vocabulary": tfidf_vocabulary,
        "idf_values": idf_values,
        "tfidf_vectors": tfidf_vectors,
        "tfidf_sparse_vectors": tfidf_sparse_vectors,
        "tfidf_magnitudes": tfidf_magnitudes,
    }


def search_documents(query, top_k=SEARCH_TOP_K, search_index=None):
    search_index = search_index or build_search_index()
    query = (query or "").strip()

    if not query:
        return []

    query_tfidf_vector = query_to_tfidf_vector(
        query,
        search_index["tfidf_vocabulary"],
        search_index["idf_values"],
    )
    query_sparse = vector_to_sparse(query_tfidf_vector)
    query_magnitude = sparse_magnitude(query_sparse)

    if query_magnitude == 0:
        return []

    scored_documents = []
    for doc_id, doc_sparse_vector in search_index["tfidf_sparse_vectors"].items():
        cosine_score = cosine_similarity_sparse(
            query_sparse,
            query_magnitude,
            doc_sparse_vector,
            search_index["tfidf_magnitudes"].get(doc_id, 0.0),
        )
        if cosine_score > 0:
            scored_documents.append((doc_id, cosine_score))

    top_scored_documents = heapq.nlargest(top_k, scored_documents, key=lambda item: item[1])

    results = []
    for rank, (doc_id, cosine_score) in enumerate(top_scored_documents):
        doc_vector = search_index["tfidf_vectors"].get(doc_id, [])
        euclidean_score = euclidean_distance(query_tfidf_vector, doc_vector)
        details = build_document_payload(search_index, doc_id, query) if rank < DETAIL_TOP_K else None
        results.append(
            {
                "doc_id": doc_id,
                "title": (details or {}).get("title") or search_index["records_map"].get(doc_id, {}).get("product_name", "Produk Tanpa Nama"),
                "product_url": (details or {}).get("product_url") or search_index["records_map"].get(doc_id, {}).get("product_url", ""),
                "score": round(cosine_score, 4),
                "distance": round(euclidean_score, 4),
                "snippet": (details or {}).get("snippet") or make_snippet(search_index["raw_documents"].get(doc_id, ""), query),
                "details": details,
            }
        )

    return results


@app.route("/")
def index():
    sample_query = request.args.get("q", "")
    total_documents = min(get_dataset_document_count(), DEMO_LIMIT) if DEMO_MODE else get_dataset_document_count()
    return render_template(
        "index.html",
        total_documents=total_documents,
        default_query=sample_query,
    )


@app.route("/api/documents")
def api_documents():
    search_index = build_search_index()
    documents = [
        build_document_payload(search_index, doc_id)
        for doc_id in search_index["raw_documents"]
    ]

    return jsonify(
        {
            "total_documents": len(documents),
            "documents": documents,
        }
    )


@app.route("/api/search")
def api_search():
    query = request.args.get("q", "")
    search_index = build_search_index()
    results = search_documents(query, search_index=search_index)

    return jsonify(
        {
            "query": query,
            "total_documents": len(search_index["raw_documents"]),
            "result_count": len(results),
            "results": results,
            "query_analysis": build_query_analysis(query, search_index) if query.strip() else None,
        }
    )


@app.route("/favicon.ico")
def favicon():
    return ("", 204)


if __name__ == "__main__":
    mode_str = "DEMO" if DEMO_MODE else "FULL"
    print(f"\n>>> Menjalankan Flask dalam mode: {mode_str}")
    if DEMO_MODE:
        print(f">>> Limit dokumen: {DEMO_LIMIT}")
        print(f">>> Ubah dengan: set DEMO_MODE=false atau set DEMO_LIMIT=1000")
    print(f">>> Buka: http://127.0.0.1:5000\n")

    if os.getenv("WARMUP_INDEX", "true").lower() == "true":
        print(">>> Preloading search index agar query pertama lebih cepat...")
        build_search_index()

    app.run(debug=True, use_reloader=False)
