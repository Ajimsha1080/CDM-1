"""Text, Tabular and Document Ingestion Subsystem for CDM-1.
Supports tabular structured data, unstructured narrative text and document files (.txt, .json, .csv, .pdf).
Preserves extracted information, associates source provenance, and reports extraction uncertainty and failures.
"""

from typing import Dict, List, Optional, Any, Union
import os
import json
import time
from pydantic import BaseModel, Field


class ExtractedModalityContent(BaseModel):
    """Information extracted from a single modality source."""
    modality: str  # 'text', 'tabular', 'document'
    source_identifier: str
    extracted_text: str = ""
    extracted_properties: Dict[str, Any] = Field(default_factory=dict)
    extraction_confidence: float = 1.0
    extraction_status: str = "success"  # 'success', 'partial', 'failed'
    errors: List[str] = Field(default_factory=list)
    timestamp: float = Field(default_factory=time.time)


class MultimodalIngestionResult(BaseModel):
    """Unified representation of ingested multimodal inputs."""
    unified_text: str
    structured_features: Dict[str, Any] = Field(default_factory=dict)
    modality_contents: List[ExtractedModalityContent] = Field(default_factory=list)
    overall_extraction_uncertainty: float = 0.0
    extraction_failures: List[str] = Field(default_factory=list)


class MultimodalProcessor:
    """Processes diverse multimodal inputs into structured operational context."""

    def __init__(self):
        pass

    def process_text_and_tabular(
        self,
        text: str,
        structured_features: Optional[Dict[str, Any]] = None,
    ) -> ExtractedModalityContent:
        """Processes standard narrative text and tabular features."""
        feats = dict(structured_features or {})
        return ExtractedModalityContent(
            modality="tabular" if feats else "text",
            source_identifier="user_input_payload",
            extracted_text=text,
            extracted_properties=feats,
            extraction_confidence=1.0 if text.strip() else 0.5,
            extraction_status="success" if text.strip() else "partial",
        )

    def process_document(
        self,
        document_content: Union[str, bytes],
        filename: str,
        file_type: Optional[str] = None,
    ) -> ExtractedModalityContent:
        """Extracts structured text and entities from document payloads (.txt, .json, .csv, .pdf)."""
        ftype = (file_type or os.path.splitext(filename)[1]).lower().replace(".", "")
        errors = []

        try:
            if isinstance(document_content, bytes):
                # Attempt decoding text
                try:
                    text_str = document_content.decode("utf-8")
                except UnicodeDecodeError:
                    text_str = document_content.decode("latin-1", errors="replace")
            else:
                text_str = str(document_content)

            extracted_props: Dict[str, Any] = {"file_type": ftype, "char_count": len(text_str)}

            if ftype == "json":
                parsed = json.loads(text_str)
                if isinstance(parsed, dict):
                    extracted_props.update(parsed)
                text_summary = json.dumps(parsed)[:500]
            elif ftype == "csv":
                lines = [line.strip() for line in text_str.split("\n") if line.strip()]
                extracted_props["row_count"] = len(lines)
                text_summary = "\n".join(lines[:5])
            else:
                # Text or PDF text stream
                text_summary = text_str[:2000]

            conf = 0.95 if len(text_str) > 20 else 0.60

            return ExtractedModalityContent(
                modality="document",
                source_identifier=filename,
                extracted_text=text_summary,
                extracted_properties=extracted_props,
                extraction_confidence=conf,
                extraction_status="success",
            )
        except Exception as e:
            errors.append(f"Document parsing error for '{filename}': {str(e)}")
            return ExtractedModalityContent(
                modality="document",
                source_identifier=filename,
                extracted_text="",
                extraction_confidence=0.0,
                extraction_status="failed",
                errors=errors,
            )

    def ingest(
        self,
        text: str,
        structured_features: Optional[Dict[str, Any]] = None,
        documents: Optional[List[Dict[str, Any]]] = None,
    ) -> MultimodalIngestionResult:
        """Unified ingestion combining text, tabular features and documents."""
        contents: List[ExtractedModalityContent] = []
        failures: List[str] = []

        # 1. Text & Tabular
        base_mod = self.process_text_and_tabular(text, structured_features)
        contents.append(base_mod)

        unified_texts = [text] if text.strip() else []
        unified_features = dict(structured_features or {})

        # 2. Ingest Documents
        if documents:
            for doc in documents:
                d_content = doc.get("content", "")
                d_name = doc.get("name", "document.txt")
                d_res = self.process_document(d_content, d_name, doc.get("type"))
                contents.append(d_res)
                if d_res.extraction_status == "success":
                    if d_res.extracted_text:
                        unified_texts.append(f"[Document: {d_name}]\n{d_res.extracted_text}")
                    unified_features[f"doc_{d_name}"] = d_res.extracted_properties
                else:
                    failures.extend(d_res.errors)

        # Calculate overall extraction uncertainty
        if contents:
            avg_conf = sum(c.extraction_confidence for c in contents) / len(contents)
            uncertainty = round(1.0 - avg_conf, 4)
        else:
            uncertainty = 0.5

        return MultimodalIngestionResult(
            unified_text="\n\n".join(unified_texts),
            structured_features=unified_features,
            modality_contents=contents,
            overall_extraction_uncertainty=uncertainty,
            extraction_failures=failures,
        )
