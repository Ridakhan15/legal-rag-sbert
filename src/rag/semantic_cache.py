"""
Semantic cache for the RAG pipeline.

Instead of caching on exact query string match (which almost never
hits — "termination clause?" vs "what's the termination clause?" are
different strings but the same question), this embeds each query with
the same Sentence-BERT encoder already used for retrieval, and returns
a cached answer whenever a new query's embedding is close enough to
one already answered.

In-memory list is fine for a portfolio-scale index (hundreds of
queries). For real production traffic, swap `_entries` for a Redis
sorted set or a small FAISS index keyed by query embedding — the
public interface (`get`/`set`/`stats`) wouldn't need to change.
"""
from typing import Dict, List, Optional
import time
import logging
import numpy as np

logger = logging.getLogger(__name__)


class SemanticCache:
    def __init__(
        self,
        embedder,
        similarity_threshold: float = 0.93,
        max_size: int = 500,
        ttl_seconds: Optional[int] = 3600,
    ):
        self.embedder = embedder
        self.similarity_threshold = similarity_threshold
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._entries: List[Dict] = []  # each: {embedding, query, response, ts}
        self.hits = 0
        self.misses = 0

    def _prune_expired(self):
        if self.ttl_seconds is None:
            return
        now = time.time()
        self._entries = [e for e in self._entries if now - e["ts"] < self.ttl_seconds]

    def get(self, query: str) -> Optional[Dict]:
        self._prune_expired()
        if not self._entries:
            self.misses += 1
            return None

        query_emb = self.embedder.encode(query)
        embeddings = np.stack([e["embedding"] for e in self._entries])

        query_norm = query_emb / (np.linalg.norm(query_emb) + 1e-10)
        emb_norms = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10)
        similarities = emb_norms @ query_norm

        best_idx = int(np.argmax(similarities))
        best_score = float(similarities[best_idx])

        if best_score >= self.similarity_threshold:
            self.hits += 1
            logger.info("Semantic cache HIT (similarity=%.3f) for: '%s'", best_score, query)
            cached = self._entries[best_idx]["response"]
            result = dict(cached)
            result["metadata"] = dict(result.get("metadata", {}))
            result["metadata"]["cache_hit"] = True
            result["metadata"]["cache_similarity"] = best_score
            return result

        self.misses += 1
        return None

    def set(self, query: str, response: Dict):
        query_emb = self.embedder.encode(query)
        self._entries.append(
            {"embedding": query_emb, "query": query, "response": response, "ts": time.time()}
        )
        if len(self._entries) > self.max_size:
            self._entries.pop(0)

    def stats(self) -> Dict:
        total = self.hits + self.misses
        return {
            "enabled": True,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 3) if total else 0.0,
            "size": len(self._entries),
        }
