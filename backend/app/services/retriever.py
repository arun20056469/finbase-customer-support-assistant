"""Hybrid semantic + lexical retrieval with category boosting and reranking."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from app.config import CATEGORY_KEYWORDS, get_settings
from app.services.embeddings import get_embedding_service
from app.services.vector_store import VectorStore

logger = logging.getLogger("finbase.retriever")
TOKEN_RE = re.compile(r"[₹]?\d[\d,]*(?:\.\d+)?%?|[a-z]+")
QUERY_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "do", "does", "did", "can", "could",
    "what", "when", "where", "which", "who", "how", "why", "if", "for", "of", "to", "in", "on",
    "at", "by", "with", "from", "about", "and", "or", "my", "i", "me", "you", "your", "it", "its",
    "finbase", "customer", "customers", "offer", "offers", "provide", "provides", "available",
    "get", "have", "has", "there", "that", "this", "after", "before", "within", "under", "per",
    "please", "tell", "know", "want", "need", "charge", "charges", "fee", "fees", "rate", "rates",
    "policy", "amount", "limit", "limits", "time", "days", "month", "months", "year", "years",
    "loan", "account", "card", "deposit", "payment", "payments", "bank", "banking", "service",
}


@dataclass
class RetrievedChunk:
    id: str
    text: str
    metadata: dict
    similarity: float
    score: float
    rank: int


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def detect_category(question: str) -> str | None:
    q = f" {question.lower()} "
    best_category, best_hits = None, 0
    for category, keywords in CATEGORY_KEYWORDS.items():
        # Multi-word phrases are more discriminative than single generic words.
        hits = sum(2 if " " in kw else 1 for kw in keywords if kw in q)
        if hits > best_hits:
            best_category, best_hits = category, hits
    return best_category if best_hits >= 1 else None


class Retriever:
    def __init__(self, store: VectorStore | None = None, settings=None) -> None:
        self.settings = settings or get_settings()
        self.store = store or VectorStore(self.settings)
        self._bm25: BM25Okapi | None = None
        self._bm25_ids: list[str] = []
        self._bm25_docs: dict[str, str] = {}
        self._meta_by_id: dict[str, dict] = {}
        self._reranker = None

    def _ensure_bm25(self) -> None:
        if self._bm25 is not None:
            return
        records = self.store.get_all_records()
        ids = records.get("ids", [])
        docs = records.get("documents", [])
        self._bm25_ids = list(ids)
        self._bm25_docs = dict(zip(ids, docs))
        self._meta_by_id = dict(zip(ids, records.get("metadatas", [])))
        self._bm25 = BM25Okapi([tokenize(d or "") for d in docs]) if docs else None

    def invalidate_cache(self) -> None:
        self._bm25 = None
        self._bm25_ids = []
        self._bm25_docs = {}
        self._meta_by_id = {}
        self._reranker = None

    def _rerank(self, question: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not self.settings.use_reranker or len(candidates) <= 1:
            return candidates
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(self.settings.reranker_model)
        pairs = [(question, c.text) for c in candidates]
        scores = self._reranker.predict(pairs)
        for chunk, score in zip(candidates, scores):
            chunk.score = float(score)
        return sorted(candidates, key=lambda c: c.score, reverse=True)

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        explicit_category: str | None = None,
    ) -> list[RetrievedChunk]:
        k = top_k or self.settings.top_k
        pool = max(self.settings.retrieval_pool_size, k * 5, 200)
        embedder = get_embedding_service()
        q_vec = embedder.encode_one(question)

        where = {"category": explicit_category} if explicit_category else None
        vector_hits = self.store.query(q_vec, n_results=pool, where=where)
        by_id: dict[str, RetrievedChunk] = {}
        for rank, hit in enumerate(vector_hits, start=1):
            by_id[hit["id"]] = RetrievedChunk(
                id=hit["id"],
                text=hit["text"],
                metadata=hit["metadata"],
                similarity=hit["similarity"],
                score=1.0 / (60 + rank),
                rank=rank,
            )

        if self.settings.use_hybrid_search:
            self._ensure_bm25()
            if self._bm25 and self._bm25_ids:
                all_vector = self.store.query(q_vec, n_results=max(self.store.count(), 1), include_distances_only=True)
                sim_by_id = {h["id"]: h["similarity"] for h in all_vector}
                bm25_scores = self._bm25.get_scores(tokenize(question))
                ranked_lexical = sorted(
                    range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
                )[:pool]
                alpha = self.settings.hybrid_alpha
                for rank, idx in enumerate(ranked_lexical, start=1):
                    if bm25_scores[idx] <= 0:
                        break
                    cid = self._bm25_ids[idx]
                    meta = self._meta_by_id.get(cid, {})
                    if explicit_category and meta.get("category") != explicit_category:
                        continue
                    rrf_lexical = (1 - alpha) / (60 + rank)
                    if cid in by_id:
                        by_id[cid].score += rrf_lexical
                    else:
                        by_id[cid] = RetrievedChunk(
                            id=cid,
                            text=self._bm25_docs[cid],
                            metadata=meta,
                            similarity=sim_by_id.get(cid, 0.0),
                            score=rrf_lexical,
                            rank=rank,
                        )

        # Strong category prior: the six PDFs cover disjoint product domains, so a
        # detected category is a high-precision signal against semantically similar
        # boilerplate in other handbooks. Soft boost keeps cross-category queries valid.
        hint = explicit_category or detect_category(question)
        if hint and not explicit_category:
            for chunk in by_id.values():
                if chunk.metadata.get("category") == hint:
                    chunk.score *= 3.0

        # Each PDF opens with authoritative numbered policy sections, followed by many
        # generated FAQ restatements. Boost only genuinely relevant canonical sections
        # so exact rates and conditions outrank paraphrases without letting generic
        # section headers crowd out high-similarity FAQ answers.
        canonical = [
            c for c in by_id.values()
            if (not hint or c.metadata.get("category") == hint)
            and str(c.metadata.get("section", "")).startswith("Section")
            and c.similarity >= max(0.40, self.settings.relevance_threshold + 0.05)
        ]
        for chunk in sorted(canonical, key=lambda x: x.similarity, reverse=True)[:3]:
            chunk.score *= 1.6

        candidates = sorted(by_id.values(), key=lambda c: c.score, reverse=True)
        candidates = self._rerank(question, candidates[: max(k * 3, 12)])

        threshold = self.settings.relevance_threshold
        relevant = [c for c in candidates if c.similarity >= threshold]
        # If hybrid search promoted a chunk with strong lexical evidence keep it,
        # provided its semantic similarity is not clearly unrelated.
        if not relevant and candidates and candidates[0].similarity >= threshold * 0.75:
            relevant = [c for c in candidates[:1] if c.similarity >= threshold * 0.75]

        # Distinctive-term guard: semantic embeddings alone can match generic phrasing
        # ("Does FinBase offer ...?") to unrelated FAQ questions. Require at least one
        # topic-specific query token (excluding generic banking/financial words) in the chunk.
        distinctive = set(tokenize(question)) - QUERY_STOPWORDS
        if distinctive:
            relevant = [
                c for c in relevant
                if distinctive & set(tokenize(c.text))
            ]

        # Each PDF repeats operational FAQs many times with different case IDs;
        # deduplicate by question stem so answer slots are not wasted on clones.
        seen_stems: set[str] = set()
        diverse: list[RetrievedChunk] = []
        for chunk in relevant:
            stem = re.sub(r"^Q\d+:\s*", "", str(chunk.metadata.get("section", "")))
            stem = re.split(r"\s*\(", stem)[0].strip().lower()
            if stem and stem in seen_stems:
                continue
            if stem:
                seen_stems.add(stem)
            diverse.append(chunk)

        selected = diverse[:k]
        for rank, chunk in enumerate(selected, start=1):
            chunk.rank = rank
        logger.info("Retrieved %d chunks (pool=%d, best_sim=%.3f)", len(selected), len(candidates), candidates[0].similarity if candidates else 0.0)
        return selected
