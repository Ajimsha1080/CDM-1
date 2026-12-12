"""Answers from a tenant's own documents, as found on CDM's real documentation.

Without these fixes, on CDM's own docs uploaded as a tenant's documents:
- "Which user do sandboxed commands run as?" got "The recommended action is 'auto_resolve', authorized for execution";
- "What is the refund deadline for orders shipped to Canada?", which no document answers, got an unrelated passage
  that began mid-word ("l phrase lists, not real customers..."), because words like "the" and "is" counted as a match.
"""

import os

from cdm.cognitive.engine import CognitiveEngine
from cdm.execution.tools.engineering_tools import EnhancedFileReadTool, ListDirectoryTool, RepoSearchTool
from cdm.execution.tools.file_tool import get_tenant_sandbox_dir
from cdm.inference.pipeline import CognitiveDecisionModel
from cdm.retrieval.document_extractor import DocumentExtractor
from cdm.synthesis.document_retriever import DocumentKnowledgeRetriever

SANDBOX = (
    "Commands run strictly as the unprivileged nobody user, 65534:65534, with no network and a read-only root."
)
INSTALL = "Python Version: Python 3.10 to Python 3.14. The service listens on port 8000."
LIMITS = (
    "Fixed customer-support fields are legacy. The refund_request pack is the example workflow. The world model "
    "shows what tended to follow each action. Erasing a case rebuilds the database file."
)


def _retriever():
    r = DocumentKnowledgeRetriever(load_demo_documents=False)
    for doc_id, text in (("SANDBOX", SANDBOX), ("INSTALL", INSTALL), ("LIMITS", LIMITS)):
        r.index_document({"doc_id": doc_id, "title": doc_id, "chunks": [text]}, tenant_id="t")
    return r


def test_a_question_the_documents_answer_finds_the_passage():
    found = _retriever().retrieve("Which user do sandboxed commands run as?", tenant_id="t")
    assert found and found[0].doc_id == "SANDBOX"
    # Plurals fold: 'versions' finds 'Version'
    assert _retriever().retrieve("Which Python versions are supported?", tenant_id="t")[0].doc_id == "INSTALL"


def test_a_question_no_document_answers_finds_nothing():
    r = _retriever()
    assert r.retrieve("What is the refund deadline for orders shipped to Canada?", tenant_id="t") == []
    assert r.retrieve("Who is the chief executive of the company?", tenant_id="t") == []


def test_words_like_the_and_is_are_not_a_match():
    assert _retriever().retrieve("What is the for and of it?", tenant_id="t") == []


def test_long_paragraphs_are_cut_between_words():
    words = [f"word{i}" for i in range(400)]
    chunks = DocumentExtractor.chunk_text(" ".join(words), chunk_size=200, overlap=50)
    assert len(chunks) > 5
    for c in chunks:
        assert all(w in words for w in c.content.split()), c.content[:80]
    # Every word is somewhere, and consecutive chunks overlap
    assert set(words) == {w for c in chunks for w in c.content.split()}
    assert chunks[0].content.split()[-1] in chunks[1].content.split()


def _engine(tmp_path):
    engine = CognitiveEngine(
        decision_model=CognitiveDecisionModel(is_fallback=True), db_path=str(tmp_path / "cog.db"), production_mode=True,
    )
    engine.answer_synthesizer.doc_retriever.index_document(
        {"doc_id": "SANDBOX", "title": "Sandbox architecture", "chunks": [SANDBOX]}, tenant_id="t",
    )
    return engine


def test_a_question_the_documents_answer_is_answered_from_them_not_as_a_decision(tmp_path):
    res = _engine(tmp_path).process("Which user do sandboxed commands run as?", task="classify", tenant_id="t")
    assert "65534" in res.answer and "recommended action" not in res.answer.lower()


def test_a_question_no_document_answers_says_so(tmp_path):
    res = _engine(tmp_path).process(
        "What is the refund deadline for orders shipped to Canada?", task="classify", tenant_id="t",
    )
    assert "nobody" not in res.answer and "65534" not in res.answer


def _workspace(tmp_path):
    root = str(tmp_path / "sandboxes")
    own = get_tenant_sandbox_dir(root, "acme")
    os.makedirs(os.path.join(own, "complaints"))
    with open(os.path.join(own, "complaints", "c1.txt"), "w", encoding="utf-8") as f:
        f.write("I was charged twice for one order.\n")
    return root


def test_listed_files_can_be_read_back_with_the_paths_given(tmp_path):
    """Listed relative to the shared root, a file came back as 'acme/complaints/c1.txt' and reading it failed."""
    root = _workspace(tmp_path)
    listed = ListDirectoryTool(sandbox_root=root, isolate_tenants=True).execute({"path": "complaints"}, tenant_id="acme")
    assert listed.success and listed.output["files"] == ["complaints/c1.txt"]
    read = EnhancedFileReadTool(sandbox_root=root, isolate_tenants=True).execute(
        {"path": listed.output["files"][0]}, tenant_id="acme",
    )
    assert read.success and "charged twice" in str(read.output)


def test_search_results_name_files_as_the_file_tools_take_them(tmp_path):
    root = _workspace(tmp_path)
    found = RepoSearchTool(sandbox_root=root, isolate_tenants=True).execute({"query": "charged twice"}, tenant_id="acme")
    assert found.success and [m["file"] for m in found.output["matches"]] == ["complaints/c1.txt"]


def test_the_title_and_short_numbers_count():
    """'SLA' was only in the document's title, and the '1' of 'tier 1' was dropped as too short: the right passage
    was missed."""
    r = DocumentKnowledgeRetriever(load_demo_documents=False)
    r.index_document({"doc_id": "SLA", "title": "Customer SLA policy", "chunks": [
        "Tier-1 incident response requires initial contact within 4 hours.",
        "Tier-2 incidents are reviewed weekly.",
    ]}, tenant_id="t")
    r.index_document({"doc_id": "OPS", "title": "Operations", "chunks": ["Standard health checks run every minute."]}, tenant_id="t")
    found = r.retrieve("What is the standard SLA policy for tier 1 customer tickets?", tenant_id="t")
    assert found and found[0].content.startswith("Tier-1")


def test_word_forms_match_and_the_right_passage_ranks_first():
    """Found by scripts/real_data_check.py on CDM's own documents: "Which user do sandboxed commands run as?" ranked a
    passage on sandboxed tools first, because 'sandboxed' did not match 'sandbox' in the passage naming the user."""
    from cdm.synthesis.document_retriever import _content_terms

    assert _content_terms("sandboxed commands, shipped orders, passages") == _content_terms("sandbox command ship order passage")
    r = DocumentKnowledgeRetriever(load_demo_documents=False)
    r.index_document({"doc_id": "LIMITS", "title": "Known limitations", "chunks": [
        "Sandboxed tools (shell, file I/O, network HTTP) run under strict process isolation and timeout limits."]},
        tenant_id="t")
    r.index_document({"doc_id": "SANDBOX", "title": "Sandbox architecture", "chunks": [
        "The sandbox container runs each command as the unprivileged user 65534 (nobody)."]}, tenant_id="t")
    top = r.retrieve("Which user do sandboxed commands run as?", top_k=1, tenant_id="t")
    assert top and "65534" in top[0].content
