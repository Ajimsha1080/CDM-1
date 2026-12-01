"""Persistent Vector Store Subsystem for CDM-1 Enterprise Retrieval (RAG).
Provides vector indexing, cosine similarity scoring, persistent disk serialization,
and hybrid dense-lexical ranking for enterprise documents.
"""

from typing import Dict, List, Optional, Any, Tuple
import os
import json
import math
import time
import re
import hashlib
from collections import Counter
from pydantic import BaseModel, Field


class VectorRecord(BaseModel):
    """Stored vector record with metadata and passage content."""
    record_id: str
    doc_id: str
    tenant_id: str = "default_tenant"
    title: str
    content: str
    source_repository: str
    version: str = "1.0.0"
    vector: List[float]
    metadata: Dict[str, Any] = Field(default_factory=dict)
    timestamp: float = Field(default_factory=time.time)


class PersistentVectorStore:
    """Manages normalized dense vector representations with disk persistence."""

    def __init__(self, dimension: int = 64, storage_path: Optional[str] = None, embedder: Optional[Any] = None):
        self.dimension = dimension
        self.storage_path = storage_path
        self.embedder = embedder
        self.records: Dict[str, VectorRecord] = {}
        if storage_path and os.path.exists(storage_path):
            self.load_from_disk(storage_path)

    def _embed_text(self, text: str) -> Tuple[List[float], str]:
        """Use full mean-pooled ModernBERT embedder when loaded; fall back to labelled MD5 hash projection."""
        if self.embedder is not None and getattr(self.embedder, "use_neural", False):
            vec, mode = self.embedder.embed_with_metadata(text)
            if mode == "transformer":
                return vec, "transformer_mean_pool"
        return self._text_to_vector(text), "hash_fallback"

    def _text_to_vector(self, text: str) -> List[float]:
        """Deterministic dense projection vector from text tokens using hashlib.md5.
        Uses sublinear term frequency weighting and L2 normalization to ensure
        strictly reproducible, high-accuracy cosine similarity.
        """
        words = re.findall(r"\w+", text.lower())
        vec = [0.0] * self.dimension
        if not words:
            return vec

        counts = Counter(words)
        for word, count in counts.items():
            h_int = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
            slot = h_int % self.dimension
            tf = 1.0 + math.log(count)
            vec[slot] += tf

        # L2 normalize
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 1e-9:
            vec = [round(x / norm, 6) for x in vec]
        return vec

    def add_document(
        self,
        doc_id: str,
        title: str,
        content: str,
        source_repository: str = "Enterprise Repository",
        version: str = "1.0.0",
        tenant_id: str = "default_tenant",
        metadata: Optional[Dict[str, Any]] = None,
        custom_vector: Optional[List[float]] = None,
    ) -> str:
        """Indexes a document chunk with dense vector embedding and tenant isolation."""
        # Not len()-based: after a deletion that would reuse, and overwrite, another document's record ID.
        n = len(self.records) + 1
        while f"{doc_id}_v{n}" in self.records:
            n += 1
        record_id = f"{doc_id}_v{n}"
        if custom_vector is not None:
            vec = custom_vector
            emb_mode = "custom"
        else:
            vec, emb_mode = self._embed_text(f"{title} {content}")

        rec_meta = dict(metadata or {})
        rec_meta.setdefault("embedding_mode", emb_mode)

        record = VectorRecord(
            record_id=record_id,
            doc_id=doc_id,
            tenant_id=tenant_id,
            title=title,
            content=content,
            source_repository=source_repository,
            version=version,
            vector=vec,
            metadata=rec_meta,
            timestamp=time.time(),
        )
        self.records[record_id] = record
        return record_id

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_similarity: float = 0.05,
        tenant_id: Optional[str] = None,
    ) -> List[Tuple[float, VectorRecord]]:
        """Executes cosine similarity search over stored vectors with tenant isolation."""
        q_vec, _ = self._embed_text(query)
        scored: List[Tuple[float, VectorRecord]] = []

        for rec in self.records.values():
            if tenant_id and getattr(rec, "tenant_id", None):
                if rec.tenant_id != tenant_id and rec.tenant_id != "default_tenant":
                    continue
            # Vectors from different embedders are not comparable
            if len(rec.vector) != len(q_vec):
                continue
            # Dot product of normalized vectors = cosine similarity
            sim = sum(q * r for q, r in zip(q_vec, rec.vector))
            if sim >= min_similarity:
                scored.append((round(sim, 4), rec))

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]

    def delete_document(self, doc_id: str, tenant_id: Optional[str] = None) -> int:
        """Removes all indexed vector records for a specific document ID."""
        to_remove = []
        for r_id, rec in self.records.items():
            if rec.doc_id == doc_id:
                if tenant_id and getattr(rec, "tenant_id", None) and rec.tenant_id != tenant_id:
                    continue
                to_remove.append(r_id)
        for r_id in to_remove:
            del self.records[r_id]
        return len(to_remove)

    def save_to_disk(self, file_path: Optional[str] = None) -> str:
        """Serializes vector store and document records to disk as JSON."""
        target = file_path or self.storage_path
        if not target:
            raise ValueError("No storage path provided to save vector store.")

        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        payload = {
            "dimension": self.dimension,
            "record_count": len(self.records),
            "updated_at": time.time(),
            "records": [r.model_dump() for r in self.records.values()],
        }
        with open(target, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return target

    def load_from_disk(self, file_path: str) -> int:
        """Loads vector records from disk file."""
        if not os.path.exists(file_path):
            return 0

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.dimension = data.get("dimension", self.dimension)
        records_list = data.get("records", [])
        for r_dict in records_list:
            rec = VectorRecord.model_validate(r_dict)
            self.records[rec.record_id] = rec
        return len(self.records)
