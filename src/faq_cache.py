"""Top-20 FAQ Cache with optional Redis backend and local Python fallback."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.traffic_simulator import LLM_COST_PER_REQUEST_INR, LLM_REQUESTS_PER_TURN


def _normalize_text(text: str) -> str:
    """Lowercase and strip punctuation for deterministic cache key matching."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


class FAQCache:
    """Caches Top-20 pilgrim FAQs to avoid redundant LLM API requests.

    Uses Redis when REDIS_URL is configured and reachable; otherwise uses a
    lightweight local Python dictionary plus TF-IDF cosine similarity matching
    so notebooks run cleanly without external services.
    """

    def __init__(
        self,
        faq_csv_path: str | Path,
        similarity_threshold: Optional[float] = None,
        redis_url: Optional[str] = None,
    ) -> None:
        self.faq_csv_path = Path(faq_csv_path)
        env_thresh = os.getenv("FAQ_CACHE_THRESHOLD")
        self.similarity_threshold = (
            float(similarity_threshold)
            if similarity_threshold is not None
            else (float(env_thresh) if env_thresh else 0.63)
        )
        self.redis_url = redis_url or os.getenv("REDIS_URL")
        self.redis_client = None
        self.backend_mode = "local_dict"

        self.all_faq_df = pd.read_csv(self.faq_csv_path)
        # Cache strictly the Top-20 FAQs (is_top_20 == True); long-tail FAQs go to RAG
        is_top_mask = self.all_faq_df["is_top_20"].astype(str).str.lower() == "true"
        self.faq_df = self.all_faq_df[is_top_mask].reset_index(drop=True)
        self.long_tail_faq_df = self.all_faq_df[~is_top_mask].reset_index(drop=True)
        self.local_store: Dict[str, Dict[str, Any]] = {}
        self._faq_records: List[Dict[str, Any]] = []

        self._try_connect_redis()
        self._load_faqs()

        # TF-IDF index over FAQ question + keywords for semantic-like paraphrase matching
        corpus = [
            f"{row['question']} {str(row.get('keywords', '')).replace(',', ' ')}"
            for row in self._faq_records
        ]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.faq_matrix = self.vectorizer.fit_transform(corpus)

        # Runtime telemetry counters
        self.total_queries = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.avoided_llm_requests = 0.0

    def _try_connect_redis(self) -> None:
        """Connect to Redis if available and explicitly configured."""
        if not self.redis_url:
            return
        try:
            import redis  # type: ignore

            client = redis.Redis.from_url(self.redis_url, decode_responses=True, socket_timeout=1)
            client.ping()
            self.redis_client = client
            self.backend_mode = "redis"
        except Exception:
            self.redis_client = None
            self.backend_mode = "local_dict"

    def _load_faqs(self) -> None:
        """Populate cache dictionary (and Redis if active) from CSV."""
        for _, row in self.faq_df.iterrows():
            record = {
                "faq_id": str(row["faq_id"]),
                "category": str(row["category"]),
                "question": str(row["question"]),
                "answer": str(row["answer"]),
                "keywords": str(row.get("keywords", "")),
                "is_top_20": bool(row.get("is_top_20", True)),
            }
            norm_key = _normalize_text(record["question"])
            self.local_store[norm_key] = record
            self._faq_records.append(record)

            if self.redis_client is not None:
                try:
                    self.redis_client.set(f"faq:{norm_key}", json.dumps(record))
                except Exception:
                    pass

    def lookup(self, query: str) -> Dict[str, Any]:
        """Look up a pilgrim query in the Top-20 FAQ cache.

        Returns a dictionary containing `hit` (bool), `answer`, `faq_id`,
        `match_score`, `match_type`, and `backend`.
        """
        self.total_queries += 1
        norm_query = _normalize_text(query)

        # 1. Exact normalized key lookup (Redis first if connected, else local dict)
        if self.redis_client is not None:
            try:
                raw = self.redis_client.get(f"faq:{norm_query}")
                if raw:
                    record = json.loads(raw)
                    self._record_hit()
                    return {
                        "hit": True,
                        "faq_id": record["faq_id"],
                        "category": record["category"],
                        "question": record["question"],
                        "answer": record["answer"],
                        "match_score": 1.0,
                        "match_type": "exact_redis",
                        "backend": self.backend_mode,
                    }
            except Exception:
                pass

        if norm_query in self.local_store:
            record = self.local_store[norm_query]
            self._record_hit()
            return {
                "hit": True,
                "faq_id": record["faq_id"],
                "category": record["category"],
                "question": record["question"],
                "answer": record["answer"],
                "match_score": 1.0,
                "match_type": "exact_dict",
                "backend": self.backend_mode,
            }

        # 2. Similarity matching against FAQ questions (with conservative keyword guard)
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.faq_matrix).flatten()
        best_idx = int(scores.argmax())
        best_score = float(scores[best_idx])

        # Require meaningful TF-IDF similarity before applying small keyword tie-breaker
        # to avoid false-positive cache hits on unrelated/personalized queries.
        query_tokens = set(norm_query.split())
        kw_tokens = set(_normalize_text(self._faq_records[best_idx]["keywords"]).split())
        overlap = len(query_tokens & kw_tokens)
        if best_score >= 0.35:
            boosted_score = min(1.0, best_score + (0.04 * min(overlap, 2)))
        else:
            boosted_score = best_score

        if boosted_score >= self.similarity_threshold:
            record = self._faq_records[best_idx]
            self._record_hit()
            return {
                "hit": True,
                "faq_id": record["faq_id"],
                "category": record["category"],
                "question": record["question"],
                "answer": record["answer"],
                "match_score": round(boosted_score, 3),
                "match_type": "similarity_match",
                "backend": self.backend_mode,
            }

        self.cache_misses += 1
        return {
            "hit": False,
            "faq_id": None,
            "category": None,
            "question": None,
            "answer": None,
            "match_score": round(boosted_score, 3),
            "match_type": "miss",
            "backend": self.backend_mode,
        }

    def _record_hit(self) -> None:
        self.cache_hits += 1
        self.avoided_llm_requests += LLM_REQUESTS_PER_TURN

    def reset_stats(self) -> None:
        self.total_queries = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.avoided_llm_requests = 0.0

    def get_stats(self) -> Dict[str, Any]:
        """Return cache efficiency and LLM savings metrics."""
        hit_rate = (self.cache_hits / self.total_queries * 100.0) if self.total_queries else 0.0
        savings_inr = self.avoided_llm_requests * LLM_COST_PER_REQUEST_INR
        return {
            "backend": self.backend_mode,
            "cached_faq_count": len(self._faq_records),
            "total_queries": self.total_queries,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "hit_rate_pct": round(hit_rate, 2),
            "avoided_llm_requests": round(self.avoided_llm_requests, 2),
            "estimated_savings_inr": round(savings_inr, 2),
        }
