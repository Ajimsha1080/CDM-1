"""Document and Knowledge-Base Retrieval Subsystem for CDM-1.
Supports indexing and querying verified enterprise documentation and knowledge bases.
Returns grounded passages with document identifiers, authoritative source repositories,
version metadata, and retrieval timestamps while strictly distinguishing retrieved facts
from model hypotheses.
"""

from typing import Dict, List, Optional, Any, Tuple
import math
import time
import re
from pydantic import BaseModel, Field

from cdm.retrieval.vector_store import PersistentVectorStore


class DocumentPassage(BaseModel):
    """Grounded passage retrieved from enterprise knowledge base."""
    passage_id: str
    doc_id: str
    tenant_id: str = "default_tenant"
    title: str
    content: str
    source_repository: str
    version: str = "1.0.0"
    retrieval_timestamp: float = Field(default_factory=time.time)
    relevance_score: float = 1.0
    provenance_type: str = "document_knowledge"  # 'document_knowledge', 'semantic_rule', 'external_telemetry'


MIN_TRANSFORMER_SIMILARITY = 0.88

# Words that say nothing about what a passage is about. Counting them let any question "match" some passage: on
# CDM's own documents, "What is the refund deadline for orders shipped to Canada?" was answered with an unrelated one.
_STOPWORDS = frozenset(
    "a an the is are was were be been being do does did of to in on at for with by from as and or but if then than "
    "that this these those it its what which who whom whose where when why how many much can could should would will "
    "may might must have has had not no yes i you we they he she my our your their there here about into over under "
    "any all some each".split()
)
# Share of a question's weight its words must find in a passage and its document's title. Measured on CDM's own
# documents and the demo ones: questions they answer scored 0.37 to 1.00, questions they do not answer 0.19 to 0.22.
MIN_LEXICAL_MATCH = 0.30


def _stem(w: str) -> str:
    """A light stem, the same for a word's common forms: 'sandboxed' and 'sandbox', 'shipped' and 'ship', 'passages'
    and 'passage'. On CDM's own documents, "Which user do sandboxed commands run as?" missed the passage on the
    sandbox user because 'sandboxed' did not match 'sandbox'."""
    if w.isdigit():
        return w
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    for suffix in ("ing", "ed"):
        if len(w) > len(suffix) + 3 and w.endswith(suffix):
            w = w[: -len(suffix)]
            if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "lsz":
                w = w[:-1]  # 'shipp' -> 'ship'
            break
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]  # 'configure' and 'configur(ed)' meet
    return w


def _content_terms(text: str) -> set:
    """The words that carry meaning, stemmed: 'versions' matches 'version'. Numbers stay: 'tier 1'."""
    terms = set()
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in _STOPWORDS or (len(w) < 2 and not w.isdigit()):
            continue
        terms.add(_stem(w))
    return terms


class DocumentKnowledgeRetriever:
    """Manages verified document repository indexing and multi-criteria factual retrieval."""

    def __init__(
        self,
        initial_documents: Optional[List[Dict[str, Any]]] = None,
        vector_store: Optional[PersistentVectorStore] = None,
        vector_storage_path: Optional[str] = None,
        embedder: Optional[Any] = None,
        load_demo_documents: bool = True,
    ):
        """load_demo_documents: index the three built-in demo documents. They are examples, not any
        organization's policy, so the production server turns them off and answers cite only uploads."""
        self.documents: Dict[str, Dict[str, Any]] = {}
        self.passages: List[DocumentPassage] = []
        self.embedder = embedder
        if vector_store is not None:
            self.vector_store = vector_store
            if embedder is not None and getattr(self.vector_store, "embedder", None) is None:
                self.vector_store.embedder = embedder
        elif vector_storage_path:
            self.vector_store = PersistentVectorStore(storage_path=vector_storage_path, embedder=embedder)
        elif embedder is not None:
            self.vector_store = PersistentVectorStore(embedder=embedder)
        else:
            self.vector_store = None

        # Built-in demo documents, for development and tests only
        if load_demo_documents:
            self._load_baseline_knowledge()
        if initial_documents:
            for d in initial_documents:
                self.index_document(d)

    def _load_baseline_knowledge(self) -> None:
        """Loads three demo documents: made-up examples labeled as such, never a real organization's policy."""
        base_docs = [
            {
                "doc_id": "DOC-SLA-2026",
                "title": "Demo: Corporate Service Level Agreement Policy (v2.4)",
                "source_repository": "Built-in demo document (not your policy)",
                "version": "2.4.1",
                "chunks": [
                    "Tier-1 incident response requires initial contact within 4.0 hours and resolution target within 24.0 hours.",
                    "Disputed billing items under $50.00 qualify for autonomous auto-resolution if customer account is in good standing.",
                    "Refund transactions exceeding $50.00 strictly require secondary review and authorization by an authorized Compliance Officer.",
                ],
            },
            {
                "doc_id": "DOC-INFRA-OPS",
                "title": "Demo: Infrastructure Incident Remediation Runbook",
                "source_repository": "Built-in demo document (not your policy)",
                "version": "3.1.0",
                "chunks": [
                    "Direct database drop or record deletion actions are strictly prohibited in autonomous execution tiers without executive sign-off.",
                    "Cluster nodes reporting memory pressure above 85% must undergo safe telemetry diagnosis prior to service isolation.",
                    "Standard health checks must be executed every 60 seconds across all production gateway nodes.",
                ],
            },
            {
                "doc_id": "DOC-DATA-PRIVACY",
                "title": "Demo: Global Data Protection and Privacy Compliance",
                "source_repository": "Built-in demo document (not your policy)",
                "version": "4.0.0",
                "chunks": [
                    "Customer PII including full credit card numbers and passwords must be redacted from operational logs and telemetry traces.",
                    "Account deactivation requests require verified user identity confirmation.",
                ],
            },
        ]
        for d in base_docs:
            self.index_document(d)

    def index_document(self, doc_dict: Dict[str, Any], tenant_id: str = "default_tenant") -> None:
        """Indexes a document and slices it into searchable grounded passages with tenant isolation."""
        doc_id = doc_dict["doc_id"]
        title = doc_dict.get("title", "Untitled Document")
        repo = doc_dict.get("source_repository", "Enterprise Repository")
        version = doc_dict.get("version", "1.0.0")
        chunks = doc_dict.get("chunks", [])

        # Re-indexing replaces this tenant's previous copy instead of duplicating passages.
        self.delete_document(doc_id, tenant_id=tenant_id)

        existing_doc = self.documents.get(doc_id)
        doc_key = doc_id if existing_doc is None else f"{tenant_id}:{doc_id}"
        self.documents[doc_key] = {
            "title": title,
            "source_repository": repo,
            "version": version,
            "chunks_count": len(chunks),
            "tenant_id": tenant_id,
        }

        for idx, chunk in enumerate(chunks):
            passage = DocumentPassage(
                passage_id=f"{doc_id}_p{idx + 1}",
                doc_id=doc_id,
                tenant_id=tenant_id,
                title=title,
                content=chunk,
                source_repository=repo,
                version=version,
                retrieval_timestamp=time.time(),
            )
            self.passages.append(passage)
            if self.vector_store is not None:
                self.vector_store.add_document(
                    doc_id=doc_id,
                    title=title,
                    content=chunk,
                    source_repository=repo,
                    version=version,
                    tenant_id=tenant_id,
                    metadata={"passage_id": passage.passage_id},
                )

    def delete_document(self, doc_id: str, tenant_id: Optional[str] = None) -> int:
        """Deletes a document and its passages from the retriever and vector store."""
        removed_count = 0
        new_passages = []
        for p in self.passages:
            if p.doc_id == doc_id:
                if tenant_id and p.tenant_id != tenant_id:
                    new_passages.append(p)
                    continue
                removed_count += 1
            else:
                new_passages.append(p)
        self.passages = new_passages
        for key in (doc_id, f"{tenant_id}:{doc_id}"):
            if key in self.documents and (not tenant_id or self.documents[key].get("tenant_id") == tenant_id):
                del self.documents[key]
        if self.vector_store is not None:
            self.vector_store.delete_document(doc_id=doc_id, tenant_id=tenant_id)
        return removed_count

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.1,
        tenant_id: Optional[str] = None,
    ) -> List[DocumentPassage]:
        """Retrieves passages matching the query with verified provenance and tenant isolation.
        Supports hybrid dense-vector + lexical token retrieval when vector store is present.
        Guaranteed zero fabrication: only existing indexed passages can be returned.
        """
        q_terms = _content_terms(query)
        # Keyed by (tenant, passage): the same file uploaded by two tenants yields identical passage IDs.
        scores_by_id: Dict[Tuple[str, str], float] = {}

        # Filter candidate passages by tenant
        tenant_passages = [
            p for p in self.passages
            if not tenant_id or p.tenant_id == tenant_id or p.tenant_id == "default_tenant"
        ]

        passage_map = {(p.tenant_id, p.passage_id): p for p in tenant_passages}

        # 1. Lexical scoring: the share of the question's weight found in the passage, each word weighted by how rare
        # it is among these passages. A word every passage has counts little; a word none has counts fully against.
        # A document's title says what its passages are about: "SLA" was only in the title of the SLA policy
        p_terms = {(p.tenant_id, p.passage_id): _content_terms(f"{p.title} {p.content}") for p in tenant_passages}
        n = len(tenant_passages)
        weight = {w: math.log((n + 1) / (sum(w in t for t in p_terms.values()) + 1)) + 1 for w in q_terms}
        total = sum(weight.values())
        for p_id, terms in p_terms.items():
            matched = q_terms & terms
            if matched and total > 0:
                score = round(sum(weight[w] for w in matched) / total, 4)
                if score >= MIN_LEXICAL_MATCH:
                    scores_by_id[p_id] = score

        # 2. Dense vector similarity scoring (if vector store enabled)
        if self.vector_store is not None:
            v_matches = self.vector_store.search(query, top_k=top_k * 2, min_similarity=min_score, tenant_id=tenant_id)
            for v_score, rec in v_matches:
                if rec.metadata.get("embedding_mode") == "transformer_mean_pool":
                    # Mean-pooled ModernBERT scores unrelated text up to ~0.87; rescale the usable range
                    if v_score < MIN_TRANSFORMER_SIMILARITY:
                        continue
                    v_score = round(0.5 + 0.5 * (v_score - MIN_TRANSFORMER_SIMILARITY) / (1.0 - MIN_TRANSFORMER_SIMILARITY), 4)
                p_id = (rec.tenant_id, rec.metadata.get("passage_id") or rec.record_id)
                if p_id in scores_by_id:
                    # Hybrid fusion: 50% lexical + 50% vector similarity
                    scores_by_id[p_id] = round(0.5 * scores_by_id[p_id] + 0.5 * v_score, 4)
                elif p_id in passage_map and v_score >= min_score:
                    p = passage_map[p_id]
                    if not tenant_id or p.tenant_id == tenant_id or p.tenant_id == "default_tenant":
                        scores_by_id[p_id] = round(v_score * 0.7, 4)

        scored_passages: List[Tuple[float, DocumentPassage]] = []
        for p_id, score in scores_by_id.items():
            if score >= min_score and p_id in passage_map:
                p = passage_map[p_id]
                matched = DocumentPassage(
                    passage_id=p.passage_id,
                    doc_id=p.doc_id,
                    tenant_id=p.tenant_id,
                    title=p.title,
                    content=p.content,
                    source_repository=p.source_repository,
                    version=p.version,
                    retrieval_timestamp=time.time(),
                    relevance_score=score,
                    provenance_type="document_knowledge",
                )
                scored_passages.append((score, matched))

        scored_passages.sort(key=lambda x: x[0], reverse=True)
        return [p for _, p in scored_passages[:top_k]]
