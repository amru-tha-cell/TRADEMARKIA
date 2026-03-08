import faiss
import numpy as np

class VectorDB:

    def __init__(self, dimension):

        self.index = faiss.IndexFlatL2(dimension)
        self.documents = []

    def add_documents(self, embeddings, documents):

        self.index.add(np.array(embeddings).astype("float32"))
        self.documents = documents

    def search(self, query_embedding, k=5):

        distances, indices = self.index.search(
            np.array([query_embedding]).astype("float32"), k
        )

        results = [self.documents[i] for i in indices[0]]

        return results