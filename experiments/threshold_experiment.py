from cache.semantic_cache import SemanticCache
from embeddings.embedding_model import EmbeddingModel


def run_threshold_experiment():

    embedder = EmbeddingModel()

    queries = [
        "space missions",
        "NASA satellite launch",
        "space shuttle program",
        "graphics rendering techniques",
        "3D computer graphics"
    ]

    thresholds = [0.7, 0.8, 0.85, 0.9]

    for t in thresholds:

        print(f"\nTesting Threshold = {t}\n")

        cache = SemanticCache(threshold=t)

        for q in queries:

            emb = embedder.encode_query(q)

            hit, entry, sim = cache.lookup(emb)

            if hit:
                print(f"HIT: {q}")
            else:
                print(f"MISS: {q}")
                cache.store(q, emb, "dummy_result", 0)

        print("Cache Stats:", cache.stats())


if __name__ == "__main__":
    run_threshold_experiment()