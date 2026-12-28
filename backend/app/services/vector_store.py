"""Persistent ChromaDB vector store with hash-based incremental indexing."""

from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
from typing import Any

import chromadb

from app import config as _app_config  # noqa: F401 - sets ANONYMIZED_TELEMETRY before chromadb init
from app.config import get_settings
from app.services.chunking import Chunk, build_chunks
from app.services.document_loader import load_all_documents
from app.services.embeddings import get_embedding_service

logger = logging.getLogger("finbase.vector_store")
MANIFEST_FILE = "index_manifest.json"


class VectorStore:
    def __init__(self, settings=None) -> None:
        settings = settings or get_settings()
        self.settings = settings
        settings.vector_path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(settings.vector_path))
        self.collection = self.client.get_or_create_collection(
            name=settings.collection_name,
            metadata={"hnsw:space": "cosine", "embedding_model": settings.embedding_model},
        )
        self.manifest_path: Path = settings.vector_path / MANIFEST_FILE

    def _read_manifest(self) -> dict[str, Any]:
        if self.manifest_path.exists():
            try:
                return json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                logger.warning("Corrupt index manifest; rebuilding")
        return {}

    def _write_manifest(self, manifest: dict[str, Any]) -> None:
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def count(self) -> int:
        return self.collection.count()

    def get_all_records(self) -> dict[str, Any]:
        return self.collection.get(include=["documents", "metadatas"])

    def index_documents(self, force: bool = False) -> dict[str, int]:
        """Rebuild only changed PDFs. Returns counts of added/removed chunks."""
        docs = load_all_documents()
        manifest = self._read_manifest()
        current_hashes = {d.source: d.sha256 for d in docs}
        config_signature = {
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
            "embedding_model": self.settings.embedding_model,
        }
        needs_full_rebuild = (
            force
            or manifest.get("config") != config_signature
            or manifest.get("sources") != current_hashes
            or manifest.get("chunk_count") != self.count()
            or self.count() == 0
        )
        if not needs_full_rebuild:
            logger.info("Vector index up to date (%d chunks)", self.count())
            return {"added": 0, "removed": 0}

        if force or manifest.get("config") != config_signature:
            existing = self.collection.get(include=[])
            if existing["ids"]:
                self.collection.delete(ids=existing["ids"])
            changed_docs = docs
            removed = len(existing["ids"])
        else:
            changed_sources = {
                name for name, digest in current_hashes.items() if manifest.get("sources", {}).get(name) != digest
            }
            stale_sources = set(manifest.get("sources", {})) - set(current_hashes)
            changed_sources |= stale_sources
            changed_docs = [d for d in docs if d.source in changed_sources]
            removed = 0
            for source in changed_sources:
                old = self.collection.get(where={"source": source}, include=[])
                if old["ids"]:
                    self.collection.delete(ids=old["ids"])
                    removed += len(old["ids"])

        chunks: list[Chunk] = build_chunks(
            changed_docs,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        del docs, changed_docs
        gc.collect()
        indexed_count = len(chunks)
        if chunks:
            embedder = get_embedding_service()
            batch_size = 16
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start : start + batch_size]
                texts = [c.text for c in batch]
                vectors = embedder.encode(texts)
                self.collection.upsert(
                    ids=[c.chunk_id for c in batch],
                    documents=texts,
                    metadatas=[c.metadata for c in batch],
                    embeddings=vectors,
                )
                del texts, vectors
            del chunks
            gc.collect()
        self._write_manifest(
            {"config": config_signature, "sources": current_hashes, "chunk_count": self.count()}
        )
        logger.info("Indexed %d chunks (%d added, %d removed)", indexed_count, indexed_count, removed)
        return {"added": indexed_count, "removed": removed}

    def query(
        self,
        embedding: list[float],
        n_results: int = 20,
        where: dict[str, Any] | None = None,
        include_distances_only: bool = False,
    ) -> list[dict[str, Any]]:
        include = ["distances"] if include_distances_only else ["documents", "metadatas", "distances"]
        result = self.collection.query(
            query_embeddings=[embedding],
            n_results=min(n_results, max(self.count(), 1)),
            where=where,
            include=include,
        )
        out: list[dict[str, Any]] = []
        if not result["ids"] or not result["ids"][0]:
            return out
        for idx, chunk_id in enumerate(result["ids"][0]):
            distance = float(result["distances"][0][idx]) if result.get("distances") else 1.0
            out.append(
                {
                    "id": chunk_id,
                    "text": result["documents"][0][idx] if result.get("documents") else "",
                    "metadata": result["metadatas"][0][idx] if result.get("metadatas") else {},
                    "distance": distance,
                    "similarity": max(0.0, min(1.0, 1.0 - distance)),
                }
            )
        return out

    def indexed_sources(self) -> list[str]:
        manifest = self._read_manifest()
        return sorted(manifest.get("sources", {}).keys())
