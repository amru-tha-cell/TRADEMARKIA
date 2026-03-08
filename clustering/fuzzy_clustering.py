from sklearn.mixture import GaussianMixture

class FuzzyClustering:

    def __init__(self, n_clusters=10):

        self.model = GaussianMixture(
            n_components=n_clusters,
            covariance_type='full'
        )

    def fit(self, embeddings):

        self.model.fit(embeddings)

    def get_cluster_probabilities(self, embeddings):

        return self.model.predict_proba(embeddings)

    def get_dominant_cluster(self, embedding):

        probs = self.model.predict_proba([embedding])[0]
        return probs.argmax()