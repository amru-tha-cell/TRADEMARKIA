from data.load_dataset import load_data
from embeddings.embedding_model import EmbeddingModel
from clustering.fuzzy_clustering import FuzzyClustering


def analyze_clusters():

    documents, labels, categories = load_data()

    embedder = EmbeddingModel()
    embeddings = embedder.encode_documents(documents)

    cluster_model = FuzzyClustering(n_clusters=10)
    cluster_model.fit(embeddings)

    probabilities = cluster_model.get_cluster_probabilities(embeddings)

    print("\n===== SAMPLE DOCUMENTS PER CLUSTER =====\n")

    for cluster_id in range(10):

        print(f"\nCluster {cluster_id} examples:\n")

        docs_in_cluster = []

        for i, probs in enumerate(probabilities):
            if probs.argmax() == cluster_id:
                docs_in_cluster.append(documents[i])

        for doc in docs_in_cluster[:3]:
            print(doc[:300])
            print("----")

    print("\n===== BOUNDARY DOCUMENTS =====\n")

    for i, probs in enumerate(probabilities):

        sorted_probs = sorted(probs, reverse=True)

        if sorted_probs[0] - sorted_probs[1] < 0.1:

            print("Document with uncertain cluster:")
            print(documents[i][:300])
            print("Cluster probabilities:", probs)
            print("------")


if __name__ == "__main__":
    analyze_clusters()