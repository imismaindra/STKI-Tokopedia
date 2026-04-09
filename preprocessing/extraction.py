from collections import Counter
import math

from preprocessing.cleaner import clean_text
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
			tf = count / token_total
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
	tokens = tokenize(cleaned_query)
	filtered_tokens = remove_stopwords(tokens)
	stemmed_tokens = stem_tokens(filtered_tokens)
	vocab_index = {token: idx for idx, token in enumerate(vocabulary)}

	return bag_of_words(stemmed_tokens, vocab_index)


def query_to_tfidf_vector(query, vocabulary, idf_values):
	cleaned_query = clean_text(query)
	tokens = tokenize(cleaned_query)
	filtered_tokens = remove_stopwords(tokens)
	stemmed_tokens = stem_tokens(filtered_tokens)

	return tfidf_vector(stemmed_tokens, vocabulary, idf_values)
