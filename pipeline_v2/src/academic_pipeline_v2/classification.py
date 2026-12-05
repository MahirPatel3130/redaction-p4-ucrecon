from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import ClassificationConfig
from .inference import InferenceBackend
from .models import CanonicalDocument, DocumentClassification, DocumentRecord, DocumentType


class RawClassification(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_type: Literal["cv", "recommendation_letter", "other"]
    confidence: float = Field(ge=0, le=1)
    reason_code: Literal[
        "academic_cv", "recommendation_letter", "other_document", "insufficient_evidence"
    ]


CV_SIGNAL = re.compile(
    r"(?im)^\s*(education|academic appointments?|employment|publications?|research interests?|"
    r"curriculum vitae)\s*:?[ \t]*$"
)
LETTER_SIGNAL = re.compile(
    r"(?i)\b(recommend(?:ation|ed|ing)?|letter of reference|pleasure to support|"
    r"strongly support|candidate for|sincerely)\b"
)


def _model_text(text: str, limit: int = 12000) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + "\n[[MIDDLE OMITTED]]\n" + text[-half:]


def classify_document(record: DocumentRecord, canonical: CanonicalDocument,
                      backend: InferenceBackend, config: ClassificationConfig) -> tuple[
                          DocumentClassification, dict[str, int | float]]:
    cv_signals = len(CV_SIGNAL.findall(canonical.text))
    letter_signals = len(LETTER_SIGNAL.findall(canonical.text))
    filename_type = record.document_type

    if filename_type == DocumentType.CV and cv_signals >= 1 and letter_signals == 0:
        return DocumentClassification(
            application_id=record.application_id, document_id=record.document_id,
            document_type=DocumentType.CV, confidence=0.99, source="deterministic",
            reason_code="filename_and_cv_content_agree"), {"calls": 0}
    if filename_type == DocumentType.LETTER and letter_signals >= 1 and cv_signals < 2:
        return DocumentClassification(
            application_id=record.application_id, document_id=record.document_id,
            document_type=DocumentType.LETTER, confidence=0.99, source="deterministic",
            reason_code="filename_and_letter_content_agree"), {"calls": 0}
    if cv_signals >= 2 and letter_signals == 0:
        return DocumentClassification(
            application_id=record.application_id, document_id=record.document_id,
            document_type=DocumentType.CV, confidence=0.97, source="deterministic",
            reason_code="cv_content_signals"), {"calls": 0}
    if letter_signals >= 2 and cv_signals < 2:
        return DocumentClassification(
            application_id=record.application_id, document_id=record.document_id,
            document_type=DocumentType.LETTER, confidence=0.97, source="deterministic",
            reason_code="letter_content_signals"), {"calls": 0}

    if not config.use_model_for_ambiguous:
        return DocumentClassification(
            application_id=record.application_id, document_id=record.document_id,
            document_type=DocumentType.OTHER, confidence=1.0, source="deterministic",
            reason_code="ambiguous_document_excluded"), {"calls": 0}

    prompt = (
        "TASK=document_classification\n"
        "Classify the source as an academic CV, a recommendation/reference letter, or other. "
        "Use other when evidence is insufficient. Do not return source text.\n\nSOURCE_TEXT:\n"
        + _model_text(canonical.text)
    )
    response = backend.complete(
        "document_classification", prompt, RawClassification.model_json_schema(), 256)
    raw = RawClassification.model_validate(response.payload)
    kind = DocumentType(raw.document_type)
    if raw.confidence < config.minimum_confidence:
        kind = DocumentType.OTHER
        reason = "model_confidence_below_threshold"
    else:
        reason = raw.reason_code
    return DocumentClassification(
        application_id=record.application_id, document_id=record.document_id,
        document_type=kind, confidence=raw.confidence, source="model",
        reason_code=reason), {
            "calls": 1, "input_tokens": response.input_tokens or 0,
            "output_tokens": response.output_tokens or 0,
            "inference_seconds": response.latency_seconds,
        }
