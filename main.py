import os
import sys
import heapq
from functools import lru_cache

from flask import Flask, jsonify, render_template, request

from preprocessing.cleaner import clean_documents, clean_text, normalize_documents, normalize_slang
from preprocessing.extraction import (
    extract_bow_documents,
    extract_tfidf_documents,
    query_to_bow_vector,
    query_to_tfidf_vector,
    train_word2vec_model,
    extract_word2vec_documents,
    query_to_word2vec_vector,
)
from preprocessing.loader import load_review_records
from preprocessing.stemmer import stem_documents, stem_tokens
from preprocessing.stopword import remove_stopwords, remove_stopwords_documents
from preprocessing.tokenizer import tokenize_documents


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "docs", "dataset_review_tokped_lengkap.csv")

# DEMO_MODE: Set to True untuk limit dokumen (lebih cepat), False untuk semua dokumen
DEMO_MODE = os.getenv("DEMO_MODE", "true").lower() == "true"
DEMO_LIMIT = int(os.getenv("DEMO_LIMIT", "500"))  # Jumlah dokumen untuk demo
SEARCH_TOP_K = int(os.getenv("SEARCH_TOP_K", "5"))
VECTOR_PREVIEW_LIMIT = int(os.getenv("VECTOR_PREVIEW_LIMIT", "120"))
DETAIL_TOP_K = int(os.getenv("DETAIL_TOP_K", "5"))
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


def vector_magnitude(vector):
    return sum(v * v for v in vector) ** 0.5


def cosine_similarity_dense_cached(vector_a, magnitude_a, vector_b, magnitude_b):
    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    return dot_product / (magnitude_a * magnitude_b)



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


def parse_query_terms(query):
    cleaned_query = clean_text(query)
    normalized_query = normalize_slang(cleaned_query)
    query_tokens = normalized_query.split() if normalized_query else []
    filtered_tokens = remove_stopwords(query_tokens)
    stemmed_tokens = stem_tokens(filtered_tokens)

    return {
        "cleaned": cleaned_query,
        "normalized": normalized_query,
        "tokens": query_tokens,
        "filtered": filtered_tokens,
        "stemmed": stemmed_tokens,
    }


def build_relevance_explanation(query, search_index, doc_id, technique, query_tfidf_vector=None):
    query_parts = parse_query_terms(query)
    query_terms = query_parts["stemmed"]
    doc_terms = search_index["stemmed_documents"].get(doc_id, [])
    doc_tfidf_vector = search_index["tfidf_vectors"].get(doc_id, [])
    tfidf_vocabulary = search_index["tfidf_vocabulary"]
    vocab_index = {term: idx for idx, term in enumerate(tfidf_vocabulary)}

    top_terms = []
    seen_terms = set()
    for term in query_terms:
        if term in seen_terms:
            continue
        seen_terms.add(term)

        term_index = vocab_index.get(term)
        if term_index is None:
            continue

        query_weight = 0.0
        if query_tfidf_vector is not None and term_index < len(query_tfidf_vector):
            query_weight = query_tfidf_vector[term_index]

        document_weight = 0.0
        if term_index < len(doc_tfidf_vector):
            document_weight = doc_tfidf_vector[term_index]

        if query_weight > 0 and document_weight > 0:
            top_terms.append(
                {
                    "term": term,
                    "query_weight": round(query_weight, 4),
                    "document_weight": round(document_weight, 4),
                    "contribution": round(query_weight * document_weight, 4),
                }
            )

    top_terms.sort(key=lambda item: item["contribution"], reverse=True)
    top_terms = top_terms[:5]

    technique_label = {
        "tfidf": "TF-IDF",
        "cbow": "Word2Vec CBOW",
        "skipgram": "Word2Vec Skip-gram",
    }.get(technique, technique)

    if technique == "tfidf":
        formula = "cosine(q, d) = Σ(q_i × d_i) / (||q|| × ||d||)"
        summary = "Term dengan kontribusi terbesar dihitung dari perkalian bobot query dan dokumen."
    else:
        formula = "cosine(q, d) = Σ(q_i × d_i) / (||q|| × ||d||), dengan vektor embedding rata-rata berbobot TF-IDF"
        summary = "Kata yang masih tumpang tindih dipakai sebagai penjelas, sementara skor utamanya berasal dari kedekatan vektor embedding."

    if top_terms:
        dominant_terms = ", ".join(term["term"] for term in top_terms[:3])
        summary = f"Term dominan: {dominant_terms}. {summary}"
    else:
        summary = "Tidak ada term tumpang tindih yang kuat; skor terutama datang dari kedekatan vektor."

    return {
        "technique": technique_label,
        "formula": formula,
        "summary": summary,
        "top_terms": top_terms,
    }


def build_query_analysis(query, search_index):
    query_parts = parse_query_terms(query)

    if query:
        query_bow_vector = query_to_bow_vector(query, search_index["bow_vocabulary"])
        query_tfidf_vector = query_to_tfidf_vector(
            query,
            search_index["tfidf_vocabulary"],
            search_index["idf_values"],
        )
        query_cbow_vector = query_to_word2vec_vector(
            query,
            search_index["w2v_cbow_model"],
            tfidf_vocabulary=search_index["tfidf_vocabulary"],
            idf_values=search_index["idf_values"],
        )
        query_sg_vector = query_to_word2vec_vector(
            query,
            search_index["w2v_skipgram_model"],
            tfidf_vocabulary=search_index["tfidf_vocabulary"],
            idf_values=search_index["idf_values"],
        )
    else:
        query_bow_vector = []
        query_tfidf_vector = []
        query_cbow_vector = []
        query_sg_vector = []

    return {
        "original": query,
        "cleaned": query_parts["cleaned"],
        "normalized": query_parts["normalized"],
        "tokens": query_parts["tokens"],
        "filtered": query_parts["filtered"],
        "stemmed": query_parts["stemmed"],
        "bow_vector": format_vector(query_bow_vector),
        "tfidf_vector": format_vector(query_tfidf_vector),
        "w2v_cbow_vector": format_vector(query_cbow_vector),
        "w2v_sg_vector": format_vector(query_sg_vector),
    }


def build_document_payload(search_index, doc_id, query=""):
    raw_text = search_index["raw_documents"].get(doc_id, "")
    record = search_index["records_map"].get(doc_id, {})
    bow_preview, bow_truncated_count = preview_vector(search_index["bow_vectors"].get(doc_id, []))
    tfidf_preview, tfidf_truncated_count = preview_vector(search_index["tfidf_vectors"].get(doc_id, []))

    w2v_cbow_vec = search_index.get("w2v_cbow_vectors", {}).get(doc_id, [])
    w2v_sg_vec = search_index.get("w2v_skipgram_vectors", {}).get(doc_id, [])
    cbow_preview, cbow_truncated = preview_vector(w2v_cbow_vec)
    sg_preview, sg_truncated = preview_vector(w2v_sg_vec)

    tokenized_preview, tokenized_truncated_count = preview_list(search_index["tokenized_documents"].get(doc_id, []))
    filtered_preview, filtered_truncated_count = preview_list(search_index["filtered_documents"].get(doc_id, []))

    stemmed_words = search_index["stemmed_documents"].get(doc_id, [])
    stemmed_preview, stemmed_truncated_count = preview_list(stemmed_words)

    cbow_model = search_index.get("w2v_cbow_model")
    w2v_vocab_words = []
    if cbow_model:
        w2v_vocab_words = [word for word in stemmed_words if word in cbow_model.wv]
    w2v_vocab_preview, w2v_vocab_truncated = preview_list(w2v_vocab_words)

    cleaned_text = search_index["clean_documents"].get(doc_id, "")
    normalized_text = search_index.get("normalized_documents", {}).get(doc_id, "")

    return {
        "doc_id": doc_id,
        "title": record.get("product_name", "Produk Tanpa Nama"),
        "product_url": record.get("product_url", ""),
        "rating": record.get("rating", ""),
        "sentiment": record.get("sentiment_label", ""),
        "review_date": record.get("review_date", ""),
        "product_variant": record.get("product_variant", ""),
        "reviewer_name": record.get("reviewer_name", ""),
        "original": preview_text(raw_text),
        "cleaned": preview_text(cleaned_text),
        "normalized": preview_text(normalized_text),
        "tokens": tokenized_preview,
        "filtered": filtered_preview,
        "stemmed": stemmed_preview,
        "w2v_vocab": w2v_vocab_preview,
        "tokens_truncated": tokenized_truncated_count,
        "filtered_truncated": filtered_truncated_count,
        "stemmed_truncated": stemmed_truncated_count,
        "w2v_vocab_truncated": w2v_vocab_truncated,
        "bow_vector": bow_preview,
        "tfidf_vector": tfidf_preview,
        "w2v_cbow_vector": cbow_preview,
        "w2v_sg_vector": sg_preview,
        "bow_vector_truncated": bow_truncated_count,
        "tfidf_vector_truncated": tfidf_truncated_count,
        "w2v_cbow_vector_truncated": cbow_truncated,
        "w2v_sg_vector_truncated": sg_truncated,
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
    
    # Slang normalization
    print("[2.5/7] Normalizing slang & abbreviations...")
    normalized_documents_map = normalize_documents(clean_documents_map)
    
    # Tokenize
    print("[3/7] Tokenizing documents...")
    tokenized_documents = tokenize_documents(normalized_documents_map)
    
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

    # Train Word2Vec
    print("[8/7] Training Word2Vec CBOW model...")
    w2v_cbow_model = train_word2vec_model(stemmed_documents, sg=0)
    print("[9/7] Training Word2Vec Skip-gram model...")
    w2v_skipgram_model = train_word2vec_model(stemmed_documents, sg=1)

    # Extract Word2Vec vectors, weighted by TF-IDF values
    print("[10/7] Extracting Word2Vec vectors (TF-IDF weighted)...")
    w2v_cbow_vectors = extract_word2vec_documents(
        stemmed_documents,
        w2v_cbow_model,
        tfidf_vocabulary=tfidf_vocabulary,
        tfidf_vectors=tfidf_vectors
    )
    w2v_skipgram_vectors = extract_word2vec_documents(
        stemmed_documents,
        w2v_skipgram_model,
        tfidf_vocabulary=tfidf_vocabulary,
        tfidf_vectors=tfidf_vectors
    )

    # Calculate magnitudes
    w2v_cbow_magnitudes = {doc_id: vector_magnitude(vec) for doc_id, vec in w2v_cbow_vectors.items()}
    w2v_skipgram_magnitudes = {doc_id: vector_magnitude(vec) for doc_id, vec in w2v_skipgram_vectors.items()}
    
    print(f"\n[SUCCESS] Index ready!")
    print(f"  - Vocabulary size: {len(tfidf_vocabulary)} terms")
    print(f"  - Document count: {len(raw_documents)}")
    print(f"  - Word2Vec Vocabulary (CBOW): {len(w2v_cbow_model.wv)} words")
    print(f"  - Word2Vec Vocabulary (Skip-gram): {len(w2v_skipgram_model.wv)} words")
    print("="*60 + "\n")

    return {
        "records_map": records_map,
        "raw_documents": raw_documents,
        "clean_documents": clean_documents_map,
        "normalized_documents": normalized_documents_map,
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
        "w2v_cbow_model": w2v_cbow_model,
        "w2v_skipgram_model": w2v_skipgram_model,
        "w2v_cbow_vectors": w2v_cbow_vectors,
        "w2v_skipgram_vectors": w2v_skipgram_vectors,
        "w2v_cbow_magnitudes": w2v_cbow_magnitudes,
        "w2v_skipgram_magnitudes": w2v_skipgram_magnitudes,
    }


def search_documents(query, top_k=SEARCH_TOP_K, search_index=None):
    search_index = search_index or build_search_index()
    query = (query or "").strip()

    if not query:
        return {
            "tfidf": [],
            "w2v_cbow": [],
            "w2v_skipgram": []
        }

    # 1. TF-IDF Search
    query_tfidf_vector = query_to_tfidf_vector(
        query,
        search_index["tfidf_vocabulary"],
        search_index["idf_values"],
    )
    query_sparse = vector_to_sparse(query_tfidf_vector)
    query_magnitude = sparse_magnitude(query_sparse)

    tfidf_results = []
    if query_magnitude > 0:
        scored_tfidf = []
        for doc_id, doc_sparse in search_index["tfidf_sparse_vectors"].items():
            score = cosine_similarity_sparse(
                query_sparse,
                query_magnitude,
                doc_sparse,
                search_index["tfidf_magnitudes"].get(doc_id, 0.0),
            )
            if score > 0:
                scored_tfidf.append((doc_id, score))
        
        top_tfidf = heapq.nlargest(top_k, scored_tfidf, key=lambda item: item[1])
        for rank, (doc_id, score) in enumerate(top_tfidf):
            doc_vector = search_index["tfidf_vectors"].get(doc_id, [])
            euclidean_score = euclidean_distance(query_tfidf_vector, doc_vector)
            details = build_document_payload(search_index, doc_id, query) if rank < DETAIL_TOP_K else None
            explanation = build_relevance_explanation(query, search_index, doc_id, "tfidf", query_tfidf_vector)
            
            tfidf_results.append({
                "doc_id": doc_id,
                "title": (details or {}).get("title") or search_index["records_map"].get(doc_id, {}).get("product_name", "Produk Tanpa Nama"),
                "product_url": (details or {}).get("product_url") or search_index["records_map"].get(doc_id, {}).get("product_url", ""),
                "score": round(score, 4),
                "distance": round(euclidean_score, 4),
                "snippet": (details or {}).get("snippet") or make_snippet(search_index["raw_documents"].get(doc_id, ""), query),
                "explanation": explanation,
                "details": details,
            })

    # 2. Word2Vec CBOW Search
    cbow_model = search_index.get("w2v_cbow_model")
    cbow_results = []
    if cbow_model:
        query_cbow = query_to_word2vec_vector(
            query,
            cbow_model,
            tfidf_vocabulary=search_index["tfidf_vocabulary"],
            idf_values=search_index["idf_values"],
        )
        query_cbow_mag = vector_magnitude(query_cbow)
        if query_cbow_mag > 0:
            scored_cbow = []
            for doc_id, doc_vector in search_index["w2v_cbow_vectors"].items():
                doc_mag = search_index["w2v_cbow_magnitudes"].get(doc_id, 0.0)
                score = cosine_similarity_dense_cached(
                    query_cbow, query_cbow_mag, doc_vector, doc_mag
                )
                if score > 0:
                    scored_cbow.append((doc_id, score))
            
            top_cbow = heapq.nlargest(top_k, scored_cbow, key=lambda item: item[1])
            for rank, (doc_id, score) in enumerate(top_cbow):
                details = build_document_payload(search_index, doc_id, query) if rank < DETAIL_TOP_K else None
                explanation = build_relevance_explanation(query, search_index, doc_id, "cbow", query_tfidf_vector)
                cbow_results.append({
                    "doc_id": doc_id,
                    "title": (details or {}).get("title") or search_index["records_map"].get(doc_id, {}).get("product_name", "Produk Tanpa Nama"),
                    "product_url": (details or {}).get("product_url") or search_index["records_map"].get(doc_id, {}).get("product_url", ""),
                    "score": round(score, 4),
                    "snippet": (details or {}).get("snippet") or make_snippet(search_index["raw_documents"].get(doc_id, ""), query),
                    "explanation": explanation,
                    "details": details,
                })

    # 3. Word2Vec Skip-gram Search
    sg_model = search_index.get("w2v_skipgram_model")
    sg_results = []
    if sg_model:
        query_sg = query_to_word2vec_vector(
            query,
            sg_model,
            tfidf_vocabulary=search_index["tfidf_vocabulary"],
            idf_values=search_index["idf_values"],
        )
        query_sg_mag = vector_magnitude(query_sg)
        if query_sg_mag > 0:
            scored_sg = []
            for doc_id, doc_vector in search_index["w2v_skipgram_vectors"].items():
                doc_mag = search_index["w2v_skipgram_magnitudes"].get(doc_id, 0.0)
                score = cosine_similarity_dense_cached(
                    query_sg, query_sg_mag, doc_vector, doc_mag
                )
                if score > 0:
                    scored_sg.append((doc_id, score))
            
            top_sg = heapq.nlargest(top_k, scored_sg, key=lambda item: item[1])
            for rank, (doc_id, score) in enumerate(top_sg):
                details = build_document_payload(search_index, doc_id, query) if rank < DETAIL_TOP_K else None
                explanation = build_relevance_explanation(query, search_index, doc_id, "skipgram", query_tfidf_vector)
                sg_results.append({
                    "doc_id": doc_id,
                    "title": (details or {}).get("title") or search_index["records_map"].get(doc_id, {}).get("product_name", "Produk Tanpa Nama"),
                    "product_url": (details or {}).get("product_url") or search_index["records_map"].get(doc_id, {}).get("product_url", ""),
                    "score": round(score, 4),
                    "snippet": (details or {}).get("snippet") or make_snippet(search_index["raw_documents"].get(doc_id, ""), query),
                    "explanation": explanation,
                    "details": details,
                })

    return {
        "tfidf": tfidf_results,
        "w2v_cbow": cbow_results,
        "w2v_skipgram": sg_results
    }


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
            "result_count": {
                "tfidf": len(results["tfidf"]),
                "w2v_cbow": len(results["w2v_cbow"]),
                "w2v_skipgram": len(results["w2v_skipgram"]),
            },
            "results": results,
            "query_analysis": build_query_analysis(query, search_index) if query.strip() else None,
        }
    )


@app.route("/api/word_similarity")
def api_word_similarity():
    word = request.args.get("word", "").strip().lower()
    if not word:
        return jsonify({"error": "Kata tidak boleh kosong"}), 400
    
    search_index = build_search_index()
    cbow_model = search_index.get("w2v_cbow_model")
    sg_model = search_index.get("w2v_skipgram_model")
    
    # Stem the word first to match vocabulary
    stemmed_list = stem_tokens([word])
    stemmed_word = stemmed_list[0] if stemmed_list else word
    
    cbow_similar = []
    sg_similar = []
    
    # Get similar words
    if cbow_model and stemmed_word in cbow_model.wv:
        try:
            cbow_similar = [{"word": w, "score": round(float(s), 4)} for w, s in cbow_model.wv.most_similar(stemmed_word, topn=10)]
        except Exception as e:
            print(f"Error CBOW most_similar: {e}")
            
    if sg_model and stemmed_word in sg_model.wv:
        try:
            sg_similar = [{"word": w, "score": round(float(s), 4)} for w, s in sg_model.wv.most_similar(stemmed_word, topn=10)]
        except Exception as e:
            print(f"Error Skip-gram most_similar: {e}")
            
    return jsonify({
        "word": word,
        "stemmed_word": stemmed_word,
        "cbow_in_vocab": stemmed_word in cbow_model.wv if cbow_model else False,
        "sg_in_vocab": stemmed_word in sg_model.wv if sg_model else False,
        "cbow_similar": cbow_similar,
        "sg_similar": sg_similar
    })


@app.route("/favicon.ico")
def favicon():
    return ("", 204)


@app.route("/labeling")
def labeling():
    return render_template("labeling.html")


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

app.run(debug=True, use_reloader=False, port=5001)