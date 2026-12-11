"""Production answers cite only documents a tenant uploaded: the built-in demo documents are for development and
tests, and are labeled as demo wherever they appear."""

from cdm.cognitive.engine import CognitiveEngine
from cdm.inference.pipeline import CognitiveDecisionModel
from cdm.synthesis.document_retriever import DocumentKnowledgeRetriever

DEMO_IDS = {"DOC-SLA-2026", "DOC-INFRA-OPS", "DOC-DATA-PRIVACY"}


def _engine(tmp_path, production_mode):
    return CognitiveEngine(
        decision_model=CognitiveDecisionModel(is_fallback=True),
        db_path=str(tmp_path / "cog.db"),
        production_mode=production_mode,
    )


def test_production_engine_has_no_demo_documents(tmp_path):
    retriever = _engine(tmp_path, production_mode=True).answer_synthesizer.doc_retriever
    assert retriever.passages == [] and retriever.documents == {}
    assert retriever.retrieve("What is the SLA for tier 1 refunds over $50?", top_k=3, tenant_id="t") == []


def test_production_engine_still_cites_uploaded_documents(tmp_path):
    retriever = _engine(tmp_path, production_mode=True).answer_synthesizer.doc_retriever
    retriever.index_document(
        {"doc_id": "OWN-1", "title": "Our refund policy", "chunks": ["Refunds over $80 need a manager."]},
        tenant_id="t",
    )
    found = retriever.retrieve("refunds over $80 manager", top_k=3, tenant_id="t")
    assert [p.doc_id for p in found] == ["OWN-1"]


def test_demo_documents_outside_production_are_labeled_as_demo(tmp_path):
    retriever = _engine(tmp_path, production_mode=False).answer_synthesizer.doc_retriever
    demo = [p for p in retriever.passages if p.doc_id in DEMO_IDS]
    assert {p.doc_id for p in demo} == DEMO_IDS
    assert all(p.title.startswith("Demo: ") and "demo" in p.source_repository.lower() for p in demo)


def test_retriever_can_start_without_demo_documents():
    assert DocumentKnowledgeRetriever(load_demo_documents=False).passages == []
