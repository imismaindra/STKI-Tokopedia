from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
_factory = StemmerFactory()
_stemmer = _factory.create_stemmer()


def stem_tokens(tokens):
    return [_stemmer.stem(token) for token in tokens]


def stem_documents(tokenized_docs):
    return {filename: stem_tokens(tokens) for filename, tokens in tokenized_docs.items()}