from sentence_transformers import SentenceTransformer

class EmbeddingModel:

    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

    def encode_documents(self, documents):
        return self.model.encode(documents)

    def encode_query(self, query):
        return self.model.encode([query])[0]