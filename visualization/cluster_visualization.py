from data.load_dataset import load_data
from embeddings.embedding_model import EmbeddingModel
from clustering.fuzzy_clustering import FuzzyClustering

from sklearn.decomposition import PCA
import matplotlib.pyplot as plt


def visualize_clusters():

    documents, _, _ = load_data()

    embedder = EmbeddingModel()
    embeddings = embedder.encode_documents(documents[:2000])

    cluster_model = FuzzyClustering(n_clusters=10)
    cluster_model.fit(embeddings)

    probs = cluster_model.get_cluster_probabilities(embeddings)

    labels = [p.argmax() for p in probs]

    pca = PCA(n_components=2)
    reduced = pca.fit_transform(embeddings)

    plt.figure(figsize=(8,6))
    plt.scatter(reduced[:,0], reduced[:,1], c=labels, cmap="tab10")

    plt.title("Cluster Visualization")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")

    plt.show()


if __name__ == "__main__":
    visualize_clusters()