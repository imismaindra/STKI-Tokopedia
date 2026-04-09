def tokenize(text):
    return text.split()

def tokenize_documents(documents):
    return {filename: tokenize(content) for filename, content in documents.items()}