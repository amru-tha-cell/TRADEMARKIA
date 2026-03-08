from fastapi import FastAPI
from data.load_dataset import load_data
from embeddings.embedding_model import EmbeddingModel
from vector_db.faiss_index import VectorDB
from clustering.fuzzy_clustering import FuzzyClustering
from cache.semantic_cache import SemanticCache

app = FastAPI()

# Load system components
documents, labels, categories = load_data()

embedder = EmbeddingModel()
doc_embeddings = embedder.encode_documents(documents)

vector_db = VectorDB(len(doc_embeddings[0]))
vector_db.add_documents(doc_embeddings, documents)

cluster_model = FuzzyClustering()
cluster_model.fit(doc_embeddings)

cache = SemanticCache()

# Query endpoint
@app.post("/query")
def query_api(query: dict):

    query_text = query["query"]

    query_embedding = embedder.encode_query(query_text)

    hit, entry, similarity = cache.lookup(query_embedding)

    if hit:

        return {
            "query": query_text,
            "cache_hit": True,
            "matched_query": entry["query"],
            "similarity_score": float(similarity),
            "result": list(entry["result"]),   # ensure list
            "dominant_cluster": int(entry["cluster"])  # convert numpy → int
        }

    results = vector_db.search(query_embedding)

    cluster = cluster_model.get_dominant_cluster(query_embedding)

    cache.store(query_text, query_embedding, results, cluster)

    return {
        "query": query_text,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": None,
        "result": list(results),   # ensure list
        "dominant_cluster": int(cluster)   # convert numpy → int
    }

# Cache stats
@app.get("/cache/stats")
def cache_stats():
    return cache.stats()

# Clear cache
@app.delete("/cache")
def clear_cache():
    cache.clear()
    return {"message": "Cache cleared"}

@app.get("/analysis/clusters")
def cluster_analysis():

    samples = {}

    probs = cluster_model.get_cluster_probabilities(doc_embeddings)

    for cluster_id in range(10):

        docs = []

        for i,p in enumerate(probs):

            if p.argmax()==cluster_id:
                docs.append(documents[i][:200])

            if len(docs)==3:
                break

        samples[f"cluster_{cluster_id}"] = docs

    return samples

from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

@app.get("/analysis/cluster-metrics")
def cluster_metrics():

    scores = {}

    for k in range(5,15):

        gmm = GaussianMixture(n_components=k)
        labels = gmm.fit_predict(doc_embeddings)

        score = silhouette_score(doc_embeddings, labels)

        scores[k] = float(score)

    return scores

from sklearn.metrics.pairwise import cosine_similarity

@app.get("/analysis/cache-threshold")
def threshold_experiment():

    thresholds = [0.7,0.8,0.85,0.9]

    queries = [
        "space missions",
        "NASA satellite launch",
        "space shuttle program",
        "computer graphics",
        "3D rendering"
    ]

    results = {}

    for t in thresholds:

        temp_cache=[]
        hit=0
        miss=0

        for q in queries:

            emb = embedder.encode_query(q)

            found=False

            for entry in temp_cache:

                sim = cosine_similarity([emb],[entry])[0][0]

                if sim>t:
                    found=True
                    hit+=1
                    break

            if not found:
                miss+=1
                temp_cache.append(emb)

        results[t] = {
            "hit":hit,
            "miss":miss,
            "hit_rate": hit/(hit+miss)
        }

    return results

import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fastapi.responses import StreamingResponse
from sklearn.decomposition import PCA

@app.get("/analysis/cluster-visualization")
def cluster_visualization():

    # reduce embeddings to 2D
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(doc_embeddings)

    # get cluster labels
    probs = cluster_model.get_cluster_probabilities(doc_embeddings)
    labels = [p.argmax() for p in probs]

    # create plot
    plt.figure(figsize=(8,6))
    plt.scatter(
        reduced[:,0],
        reduced[:,1],
        c=labels,
        cmap="tab10",
        s=10
    )

    plt.title("Cluster Visualization")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")

    # save plot to memory
    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    plt.close()

    buf.seek(0)

    return StreamingResponse(buf, media_type="image/png")