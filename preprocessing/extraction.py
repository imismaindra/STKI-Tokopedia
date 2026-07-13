from collections import Counter
import math
import numpy as np
from gensim.models import Word2Vec

from preprocessing.cleaner import clean_text, normalize_slang
from preprocessing.tokenizer import tokenize
from preprocessing.stopword import remove_stopwords
from preprocessing.stemmer import stem_tokens


def build_vocabulary(tokenized_docs):
	vocabulary = sorted({token for tokens in tokenized_docs.values() for token in tokens})
	vocab_index = {token: idx for idx, token in enumerate(vocabulary)}
	return vocabulary, vocab_index

 
def bag_of_words(tokens, vocab_index):
	vector = [0] * len(vocab_index)
	token_counts = Counter(tokens)

	for token, count in token_counts.items():
		if token in vocab_index:
			vector[vocab_index[token]] = count

	return vector


def extract_bow_documents(tokenized_docs):
	vocabulary, vocab_index = build_vocabulary(tokenized_docs)
	bow_vectors = {
		filename: bag_of_words(tokens, vocab_index)
		for filename, tokens in tokenized_docs.items()
	}
	return vocabulary, bow_vectors


def compute_idf(tokenized_docs, vocabulary):
	document_count = len(tokenized_docs)
	idf_values = []

	for term in vocabulary:
		doc_frequency = sum(1 for tokens in tokenized_docs.values() if term in tokens)
		idf = math.log((document_count + 1) / (doc_frequency + 1)) + 1
		idf_values.append(idf)

	return idf_values


def tfidf_vector(tokens, vocabulary, idf_values):
	vocab_index = {token: idx for idx, token in enumerate(vocabulary)}
	vector = [0.0] * len(vocabulary)
	token_counts = Counter(tokens)
	token_total = len(tokens)

	if token_total == 0:
		return vector

	for token, count in token_counts.items():
		if token in vocab_index:
			term_index = vocab_index[token]
			# Log TF weighting scheme
			tf = 1.0 + math.log(count)
			vector[term_index] = tf * idf_values[term_index]

	return vector


def extract_tfidf_documents(tokenized_docs):
	vocabulary, _ = build_vocabulary(tokenized_docs)
	idf_values = compute_idf(tokenized_docs, vocabulary)
	tfidf_vectors = {
		filename: tfidf_vector(tokens, vocabulary, idf_values)
		for filename, tokens in tokenized_docs.items()
	}
	return vocabulary, idf_values, tfidf_vectors


def query_to_bow_vector(query, vocabulary):
	cleaned_query = clean_text(query)
	normalized_query = normalize_slang(cleaned_query)
	tokens = tokenize(normalized_query)
	filtered_tokens = remove_stopwords(tokens)
	stemmed_tokens = stem_tokens(filtered_tokens)
	vocab_index = {token: idx for idx, token in enumerate(vocabulary)}

	return bag_of_words(stemmed_tokens, vocab_index)


def query_to_tfidf_vector(query, vocabulary, idf_values):
	cleaned_query = clean_text(query)
	normalized_query = normalize_slang(cleaned_query)
	tokens = tokenize(normalized_query)
	filtered_tokens = remove_stopwords(tokens)
	stemmed_tokens = stem_tokens(filtered_tokens)

	return tfidf_vector(stemmed_tokens, vocabulary, idf_values)


def train_word2vec_model(tokenized_docs, sg=0, vector_size=100, window=5, min_count=1):
	"""
	Train Word2Vec model on tokenized documents.
	sg=0: CBOW, sg=1: Skip-gram
	"""
	sentences = list(tokenized_docs.values())
	model = Word2Vec(
		sentences=sentences,
		vector_size=vector_size,
		window=window,
		min_count=min_count,
		workers=4,
		sg=sg,
		epochs=30
	)
	return model


def get_document_vector(tokens, model, tfidf_vocab_index=None, tfidf_vector=None):
	"""
	Calculate mean word embedding (document vector) for the given tokens,
	weighted by TF-IDF if provided.
	"""
	if tfidf_vocab_index is not None and tfidf_vector is not None:
		vectors = []
		weights = []
		for word in tokens:
			if word in model.wv and word in tfidf_vocab_index:
				idx = tfidf_vocab_index[word]
				weight = tfidf_vector[idx]
				if weight > 0:
					vectors.append(model.wv[word] * weight)
					weights.append(weight)
		if vectors:
			return (np.sum(vectors, axis=0) / np.sum(weights)).tolist()

	# Fallback to simple mean embedding
	vectors = [model.wv[word] for word in tokens if word in model.wv]
	if not vectors:
		return np.zeros(model.vector_size).tolist()
	return np.mean(vectors, axis=0).tolist()


def extract_word2vec_documents(tokenized_docs, model, tfidf_vocabulary=None, tfidf_vectors=None):
	"""
	Generate Word2Vec vectors for all tokenized documents in the corpus,
	weighted by TF-IDF if available.
	"""
	if tfidf_vocabulary is not None and tfidf_vectors is not None:
		tfidf_vocab_index = {word: idx for idx, word in enumerate(tfidf_vocabulary)}
		return {
			doc_id: get_document_vector(tokens, model, tfidf_vocab_index, tfidf_vectors.get(doc_id, []))
			for doc_id, tokens in tokenized_docs.items()
		}
	return {
		doc_id: get_document_vector(tokens, model)
		for doc_id, tokens in tokenized_docs.items()
	}


def query_to_word2vec_vector(query, model, tfidf_vocabulary=None, idf_values=None):
	"""
	Process query and convert it to a Word2Vec vector representation,
	weighted by TF-IDF if available.
	"""
	cleaned_query = clean_text(query)
	normalized_query = normalize_slang(cleaned_query)
	tokens = tokenize(normalized_query)
	filtered_tokens = remove_stopwords(tokens)
	stemmed_tokens = stem_tokens(filtered_tokens)

	if tfidf_vocabulary is not None and idf_values is not None:
		# Calculate query TF-IDF vector
		q_tfidf = tfidf_vector(stemmed_tokens, tfidf_vocabulary, idf_values)
		tfidf_vocab_index = {word: idx for idx, word in enumerate(tfidf_vocabulary)}
		return get_document_vector(stemmed_tokens, model, tfidf_vocab_index, q_tfidf)

	return get_document_vector(stemmed_tokens, model)

