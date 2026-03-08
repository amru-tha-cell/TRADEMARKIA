from cache.semantic_cache import SemanticCache
from embeddings.embedding_model import EmbeddingModel


def analyze_cache():

    embedder = EmbeddingModel()

    cache = SemanticCache(threshold=0.85)

    queries = [
        "space missions",
        "NASA satellites",
        "space exploration",
        "computer graphics rendering",
        "3D graphics processing"
    ]

    for q in queries:

        emb = embedder.encode_query(q)

        hit, entry, sim = cache.lookup(emb)

        if hit:
            print(f"CACHE HIT for query: {q}")
        else:
            print(f"CACHE MISS for query: {q}")
            cache.store(q, emb, "dummy_result", 0)

    print("\nCache Statistics:\n")
    print(cache.stats())


if __name__ == "__main__":
    analyze_cache()