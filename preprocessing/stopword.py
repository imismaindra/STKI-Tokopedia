from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

_factory = StopWordRemoverFactory()
_stopwords = set(_factory.get_stop_words())

def remove_stopwords(tokens):
    return [token for token in tokens if token not in _stopwords]

def remove_stopwords_documents(tokenized_docs):
    return {
        filename: remove_stopwords(tokens)
        for filename, tokens in tokenized_docs.items()
    }