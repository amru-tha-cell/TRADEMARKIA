from data.load_dataset import load_data
from embeddings.embedding_model import EmbeddingModel
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score


def evaluate_clusters():

    documents, _, _ = load_data()

    embedder = EmbeddingModel()
    embeddings = embedder.encode_documents(documents)

    print("\nCluster Evaluation using Silhouette Score\n")

    for k in range(5, 16):

        gmm = GaussianMixture(n_components=k)
        labels = gmm.fit_predict(embeddings)

        score = silhouette_score(embeddings, labels)

        print(f"Clusters: {k}  →  Silhouette Score: {score}")


if __name__ == "__main__":
    evaluate_clusters()