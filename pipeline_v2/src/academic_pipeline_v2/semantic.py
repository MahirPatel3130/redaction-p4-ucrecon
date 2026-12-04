from __future__ import annotations

import json
import logging
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from . import SCHEMA_VERSION
from .detectors import deterministic_spans, section_inventory
from .errors import InferenceError
from .extraction import page_for_offset, text_hash
from .inference import InferenceBackend
from .models import (
    CVExtraction, CanonicalDocument, EducationItem, EducationSection, EmploymentItem,
    EmploymentSection, EntityMention, EvidenceSpan, ExtractedField, LetterExtraction,
    ModelResponse, ProposedRelationship, PublicationAuthor, PublicationItem,
    PublicationSection, ValueStatus,
)
from .prompts import CV_PROMPT, LETTER_PROMPT, REPAIR_PROMPT
from .util import stable_id


LOG = logging.getLogger(__name__)


class RawModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _validate_status_confidence(value: Any) -> Any:
    if value.status == "model_failed" and value.model_confidence is not None:
        raise ValueError("model_failed confidence must be null")
    if value.status != "model_failed" and value.model_confidence is None:
        raise ValueError("semantic confidence is required")
    return value


class RawField(RawModel):
    value: str | int | float | bool | None
    status: Literal["found", "not_found", "uncertain", "model_failed", "not_applicable"]
    model_confidence: float | None = Field(ge=0, le=1)
    start: int | None = None
    end: int | None = None

    @model_validator(mode="after")
    def confidence_matches_status(self) -> "RawField":
        if self.status == "model_failed" and self.model_confidence is not None:
            raise ValueError("model_failed confidence must be null")
        if self.status != "model_failed" and self.model_confidence is None:
            raise ValueError("semantic confidence is required")
        if self.status == "found" and self.value is None:
            raise ValueError("found field requires a value")
        return self


class RawEducation(RawModel):
    institution: RawField
    degree_type: RawField
    field: RawField
    start_year: RawField
    end_year: RawField
    graduation_year: RawField
    model_confidence: float = Field(ge=0, le=1)
    start: int | None = None
    end: int | None = None


class RawEmployment(RawModel):
    organization: RawField
    original_title: RawField
    job_category: RawField
    position_type: RawField
    start_date: RawField
    end_date: RawField
    model_confidence: float = Field(ge=0, le=1)
    start: int | None = None
    end: int | None = None


class RawAuthor(RawModel):
    name: RawField
    author_position: int | None = Field(default=None, ge=1)
    is_applicant: bool | None = None


class RawPublication(RawModel):
    title: RawField
    doi: RawField
    publication_type: RawField
    year: RawField
    venue: RawField
    authors: list[RawAuthor] = Field(default_factory=list)
    model_confidence: float = Field(ge=0, le=1)
    start: int | None = None
    end: int | None = None


class RawEducationSection(RawModel):
    status: Literal["found", "not_found", "uncertain", "model_failed"]
    model_confidence: float | None = Field(ge=0, le=1)
    not_found_reason: str | None = None
    items: list[RawEducation] = Field(default_factory=list)

    @model_validator(mode="after")
    def confidence_matches_status(self) -> "RawEducationSection":
        return _validate_status_confidence(self)


class RawEmploymentSection(RawModel):
    status: Literal["found", "not_found", "uncertain", "model_failed"]
    model_confidence: float | None = Field(ge=0, le=1)
    not_found_reason: str | None = None
    items: list[RawEmployment] = Field(default_factory=list)

    @model_validator(mode="after")
    def confidence_matches_status(self) -> "RawEmploymentSection":
        return _validate_status_confidence(self)


class RawPublicationSection(RawModel):
    status: Literal["found", "not_found", "uncertain", "model_failed"]
    model_confidence: float | None = Field(ge=0, le=1)
    not_found_reason: str | None = None
    items: list[RawPublication] = Field(default_factory=list)

    @model_validator(mode="after")
    def confidence_matches_status(self) -> "RawPublicationSection":
        return _validate_status_confidence(self)


class RawSections(RawModel):
    education: RawEducationSection
    employment: RawEmploymentSection
    publications: RawPublicationSection


class RawMention(RawModel):
    identifier_type: str
    person_role: str = "unknown"
    text: str
    start: int
    end: int
    model_confidence: float | None = Field(ge=0, le=1)

    @model_validator(mode="after")
    def confidence_is_supplied(self) -> "RawMention":
        if self.model_confidence is None:
            raise ValueError("mention confidence is required")
        return self


class RawCV(RawModel):
    sections: RawSections
    research_fields: list[RawField] = Field(default_factory=list)
    research_methods: list[RawField] = Field(default_factory=list)
    mentions: list[RawMention] = Field(default_factory=list)


class RawEducationPayload(RawModel):
    section: RawEducationSection
    mentions: list[RawMention] = Field(default_factory=list)


class RawEmploymentPayload(RawModel):
    section: RawEmploymentSection
    mentions: list[RawMention] = Field(default_factory=list)


class RawPublicationPayload(RawModel):
    section: RawPublicationSection
    mentions: list[RawMention] = Field(default_factory=list)


class RawResearchPayload(RawModel):
    research_fields: list[RawField] = Field(default_factory=list)
    research_methods: list[RawField] = Field(default_factory=list)
    mentions: list[RawMention] = Field(default_factory=list)


class RawRelationship(RawModel):
    relationship_type: str
    source_start: int
    target_start: int
    model_confidence: float = Field(ge=0, le=1)


class RawLetter(RawModel):
    status: Literal["found", "not_found", "uncertain", "model_failed"]
    model_confidence: float | None = Field(ge=0, le=1)
    mentions: list[RawMention] = Field(default_factory=list)
    relationships: list[RawRelationship] = Field(default_factory=list)

    @model_validator(mode="after")
    def confidence_matches_status(self) -> "RawLetter":
        return _validate_status_confidence(self)


def _chunks(text: str, maximum_chars: int) -> list[tuple[int, str]]:
    if len(text) <= maximum_chars:
        return [(0, text)]
    rows: list[tuple[int, str]] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + maximum_chars)
        if end < len(text):
            boundary = text.rfind("\n", start + maximum_chars // 2, end)
            if boundary > start:
                end = boundary + 1
        rows.append((start, text[start:end]))
        start = end
    return rows


def _shift_offsets(value: Any, offset: int) -> Any:
    if isinstance(value, dict):
        shifted = {}
        for key, item in value.items():
            if key in {"start", "end", "source_start", "target_start"} and isinstance(item, int):
                shifted[key] = item + offset
            else:
                shifted[key] = _shift_offsets(item, offset)
        return shifted
    if isinstance(value, list):
        return [_shift_offsets(item, offset) for item in value]
    return value


def _merge_raw_cv(chunks: list[RawCV]) -> RawCV:
    sections: dict[str, Any] = {}
    classes = {"education": RawEducationSection, "employment": RawEmploymentSection,
               "publications": RawPublicationSection}
    for name in ("education", "employment", "publications"):
        sources = [getattr(chunk.sections, name) for chunk in chunks]
        items = [item for source in sources for item in source.items]
        found = next((source for source in sources if source.status == "found"), None)
        failed = next((source for source in sources if source.status == "model_failed"), None)
        sections[name] = classes[name](
            status="found" if items else ("model_failed" if failed else "not_found"),
            model_confidence=(found or failed or (sources[0] if sources else None)).model_confidence
            if sources else None,
            not_found_reason=None if items else f"No {name} items found across chunks",
            items=items,
        )
    return RawCV(
        sections=RawSections.model_validate(sections),
        research_fields=[item for chunk in chunks for item in chunk.research_fields],
        research_methods=[item for chunk in chunks for item in chunk.research_methods],
        mentions=[item for chunk in chunks for item in chunk.mentions],
    )


def _section_prompt(section: str, text: str) -> str:
    return (
        f"TASK=cv_{section}_extraction\n"
        f"Extract only {section} data and identifying mentions supported by this CV text. "
        "Use exact offsets relative to SOURCE_TEXT. Return a compact, complete object matching "
        "the supplied schema; do not return other CV sections.\n\nSOURCE_TEXT:\n" + text
    )


def _section_specific_cv_chunk(backend: InferenceBackend, chunk: str,
                               max_tokens: int) -> tuple[RawCV, list[Any]]:
    """Bounded fallback for a chunk whose full CV contract exhausted generation."""
    responses: list[Any] = []
    section_limit = min(max_tokens, 4096)
    publication_limit = min(max_tokens, 8192)
    education, attempts = _validated_completion(
        backend, "cv_education", _section_prompt("education", chunk),
        RawEducationPayload, section_limit)
    responses.extend(attempts)
    employment, attempts = _validated_completion(
        backend, "cv_employment", _section_prompt("employment", chunk),
        RawEmploymentPayload, section_limit)
    responses.extend(attempts)
    publications, attempts = _validated_completion(
        backend, "cv_publications", _section_prompt("publications", chunk),
        RawPublicationPayload, publication_limit)
    responses.extend(attempts)
    research, attempts = _validated_completion(
        backend, "cv_research", _section_prompt("research fields and methods", chunk),
        RawResearchPayload, section_limit)
    responses.extend(attempts)
    return RawCV(
        sections=RawSections(
            education=education.section,
            employment=employment.section,
            publications=publications.section,
        ),
        research_fields=research.research_fields,
        research_methods=research.research_methods,
        mentions=(education.mentions + employment.mentions + publications.mentions
                  + research.mentions),
    ), responses


def _merge_raw_letters(chunks: list[RawLetter]) -> RawLetter:
    """Merge letter chunks without manufacturing a status/confidence combination."""
    if any(row.status == "found" for row in chunks):
        status = "found"
    elif any(row.status == "uncertain" for row in chunks):
        status = "uncertain"
    elif any(row.status == "not_found" for row in chunks):
        status = "not_found"
    else:
        status = "model_failed"
    confidence = next((row.model_confidence for row in chunks
                       if row.model_confidence is not None), None)
    if status == "model_failed":
        confidence = None
    return RawLetter(
        status=status,
        model_confidence=confidence,
        mentions=[item for row in chunks for item in row.mentions],
        relationships=[item for row in chunks for item in row.relationships],
    )


def _validated_completion(backend: InferenceBackend, task: str, prompt: str,
                          contract: type[RawModel], max_tokens: int) -> tuple[RawModel, list[Any]]:
    responses = []
    request = prompt
    # One primary response plus two bounded schema corrections.  Correction
    # feedback contains only field locations and error types, never source text
    # values or the invalid response payload.
    for attempt in range(3):
        response = backend.complete(task, request, contract.model_json_schema(), max_tokens)
        responses.append(response)
        try:
            return contract.model_validate(response.payload), responses
        except ValidationError as exc:
            if attempt == 2:
                safe_issues = [{"location": [str(part) for part in row["loc"]],
                                "type": row["type"]}
                               for row in exc.errors(include_url=False, include_context=False,
                                                     include_input=False)]
                LOG.error("Semantic contract validation exhausted task=%s issues=%s",
                          task, json.dumps(safe_issues, separators=(",", ":")))
                raise
            issues = [{"location": [str(part) for part in row["loc"]],
                       "type": row["type"]}
                      for row in exc.errors(include_url=False, include_context=False,
                                            include_input=False)]
            request = (
                prompt
                + "\nVALIDATION_CORRECTION: The previous JSON violated the required schema at "
                + json.dumps(issues, separators=(",", ":"))
                + ". Return a complete, shorter schema-valid object. Every non-model_failed "
                  "semantic result must have numeric model_confidence. Do not add prose."
            )
    raise RuntimeError("unreachable_validation_loop")


def _status(value: str, allow_not_applicable: bool = False) -> ValueStatus:
    allowed = {item.value for item in ValueStatus}
    if not allow_not_applicable:
        allowed.discard(ValueStatus.NOT_APPLICABLE.value)
    return ValueStatus(value) if value in allowed else ValueStatus.MODEL_FAILED


def _exact_positions(text: str, expected: str, lower: int = 0,
                     upper: int | None = None) -> list[tuple[int, int]]:
    upper = len(text) if upper is None else min(len(text), upper)
    folded = text.casefold()
    needle = expected.casefold()
    result: list[tuple[int, int]] = []
    cursor = max(0, lower)
    while needle and cursor < upper:
        position = folded.find(needle, cursor, upper)
        if position < 0:
            break
        result.append((position, position + len(expected)))
        cursor = position + max(1, len(expected))
    return result


def _evidence(document: CanonicalDocument, start: int | None, end: int | None,
              expected: str | None = None,
              bounds: tuple[int | None, int | None] | None = None) -> tuple[
                  list[EvidenceSpan], list[str]]:
    flags: list[str] = []
    direct_valid = (start is not None and end is not None and 0 <= start < end <= len(document.text))
    direct_matches = bool(direct_valid and (expected is None or
                          document.text[start:end].casefold() == expected.casefold()))
    if not direct_matches:
        if expected:
            lower, upper = (bounds or (0, len(document.text)))
            valid_bounds = (isinstance(lower, int) and isinstance(upper, int)
                            and 0 <= lower < upper <= len(document.text))
            matches = _exact_positions(document.text, expected,
                                       lower if valid_bounds else 0,
                                       upper if valid_bounds else len(document.text))
            if len(matches) == 1:
                start, end = matches[0]
                flags.append("offset_recovered_by_bounded_exact_match" if valid_bounds
                             else "offset_recovered_by_unique_exact_match")
            else:
                return [], ["ungrounded_value"]
        else:
            return [], ["missing_evidence"]
    source = document.text[start:end]
    if expected and source.casefold() != expected.casefold():
        return [], ["evidence_text_mismatch"]
    page = page_for_offset(document, start, end)
    if page is None:
        return [], ["evidence_crosses_page_boundary"]
    method = None if page.extraction_method == "failed" else page.extraction_method
    return [EvidenceSpan(page=page.page, start=start, end=end, text_sha256=text_hash(source),
                         extraction_method=method)], flags


def _field(document: CanonicalDocument, raw: RawField, derived: bool = False,
           bounds: tuple[int | None, int | None] | None = None) -> ExtractedField:
    status = _status(raw.status, allow_not_applicable=True)
    value = raw.value
    evidence: list[EvidenceSpan] = []
    flags: list[str] = []
    if status == ValueStatus.FOUND and value is not None and not derived:
        evidence, flags = _evidence(document, raw.start, raw.end, str(value), bounds)
        if not evidence:
            status = ValueStatus.UNCERTAIN
    elif derived:
        flags.append("controlled_or_derived_value")
    return ExtractedField(value=value, status=status, model_confidence=raw.model_confidence,
                          evidence=evidence, validation_flags=flags)


def _item_evidence(document: CanonicalDocument, start: int | None,
                   end: int | None) -> list[EvidenceSpan]:
    evidence, _ = _evidence(document, start, end)
    return evidence


def _mentions(document: CanonicalDocument, raw_mentions: list[RawMention]) -> list[EntityMention]:
    candidates: list[tuple[RawMention, str]] = [(row, "model") for row in raw_mentions]
    for row in deterministic_spans(document.text):
        # Deterministic detections intentionally have no model confidence.  Use
        # model_construct so the strict model-response contract remains strict
        # without inventing a score for regex evidence.
        candidates.append((RawMention.model_construct(
            identifier_type=row.identifier_type, person_role="unknown",
            text=row.text, start=row.start, end=row.end, model_confidence=None), "regex"))
    accepted: dict[tuple[int, int, str], EntityMention] = {}
    allowed_types = set(EntityMention.model_fields["identifier_type"].annotation.__args__)
    allowed_roles = set(EntityMention.model_fields["person_role"].annotation.__args__)
    for raw, detector in candidates:
        if raw.identifier_type not in allowed_types:
            continue
        evidence, _ = _evidence(document, raw.start, raw.end, raw.text)
        if not evidence and detector == "model":
            for recovered_start, recovered_end in _exact_positions(document.text, raw.text):
                recovered = raw.model_copy(update={"start": recovered_start,
                                                   "end": recovered_end})
                candidates.append((recovered, detector))
            continue
        if not evidence:
            continue
        role = raw.person_role if raw.person_role in allowed_roles else "unknown"
        grounded = evidence[0]
        key = (grounded.start, grounded.end, raw.identifier_type)
        mention = EntityMention(
            mention_id=stable_id("mention", f"{document.document_id}:{grounded.start}:"
                                 f"{grounded.end}:{raw.identifier_type}"),
            identifier_type=raw.identifier_type,
            person_role=role,
            text=raw.text,
            model_confidence=raw.model_confidence,
            detector=detector,
            evidence=grounded,
            grounded=True,
            local_entity_id=stable_id("local", f"{document.document_id}:{role}:{raw.text.casefold()}"),
        )
        current = accepted.get(key)
        if current is None or (current.person_role == "unknown" and role != "unknown"):
            accepted[key] = mention
    return sorted(accepted.values(), key=lambda row: (row.evidence.start, row.evidence.end))


def _empty_field() -> RawField:
    return RawField(value=None, status="model_failed", model_confidence=None)


def _parse_cv(document: CanonicalDocument, raw: RawCV,
              inventory: dict[str, dict[str, int | bool]]) -> CVExtraction:
    flags: list[str] = []
    sections = raw.sections

    education_items: list[EducationItem] = []
    for index, item in enumerate(sections.education.items):
        bounds = (item.start, item.end)
        education_items.append(EducationItem(
            item_id=stable_id("education", f"{document.document_id}:{index}:{item.start}"),
            degree_type=_field(document, item.degree_type, bounds=bounds),
            field=_field(document, item.field, bounds=bounds),
            institution=_field(document, item.institution, bounds=bounds),
            start_year=_field(document, item.start_year, bounds=bounds),
            end_year=_field(document, item.end_year, bounds=bounds),
            graduation_year=_field(document, item.graduation_year, bounds=bounds),
            item_model_confidence=item.model_confidence,
            evidence=_item_evidence(document, item.start, item.end),
        ))
    employment_items: list[EmploymentItem] = []
    for index, item in enumerate(sections.employment.items):
        bounds = (item.start, item.end)
        employment_items.append(EmploymentItem(
            item_id=stable_id("employment", f"{document.document_id}:{index}:{item.start}"),
            organization=_field(document, item.organization, bounds=bounds),
            original_title=_field(document, item.original_title, bounds=bounds),
            job_category=_field(document, item.job_category, derived=True),
            position_type=_field(document, item.position_type, derived=True),
            start_date=_field(document, item.start_date, bounds=bounds),
            end_date=_field(document, item.end_date, bounds=bounds),
            item_model_confidence=item.model_confidence,
            evidence=_item_evidence(document, item.start, item.end),
        ))
    publication_items: list[PublicationItem] = []
    for index, item in enumerate(sections.publications.items):
        bounds = (item.start, item.end)
        publication_items.append(PublicationItem(
            item_id=stable_id("publication", f"{document.document_id}:{index}:{item.start}"),
            title=_field(document, item.title, bounds=bounds),
            doi=_field(document, item.doi, bounds=bounds),
            publication_type=_field(document, item.publication_type, derived=True),
            year=_field(document, item.year, bounds=bounds),
            venue=_field(document, item.venue, bounds=bounds),
            authors=[PublicationAuthor(name=_field(document, author.name, bounds=bounds),
                                       author_position=author.author_position,
                                       is_applicant=author.is_applicant)
                     for author in item.authors],
            item_model_confidence=item.model_confidence,
            evidence=_item_evidence(document, item.start, item.end),
        ))
    section_items = {"education": education_items, "employment": employment_items,
                     "publications": publication_items}
    section_objects: dict[str, Any] = {}
    section_classes = {"education": EducationSection, "employment": EmploymentSection,
                       "publications": PublicationSection}
    for name in ("education", "employment", "publications"):
        source = getattr(sections, name)
        validation_flags = []
        candidate_count = int(inventory.get(name, {}).get("candidate_entry_count", 0))
        if bool(inventory.get(name, {}).get("heading_found")) and not section_items[name]:
            validation_flags.append("detected_heading_without_extracted_items")
        if candidate_count and len(section_items[name]) < candidate_count:
            validation_flags.append("candidate_entry_coverage_gap")
        flags.extend(f"{name}:{flag}" for flag in validation_flags)
        section_objects[name] = section_classes[name](
            status=_status(source.status), model_confidence=source.model_confidence,
            not_found_reason=source.not_found_reason, items=section_items[name],
            validation_flags=validation_flags,
        )
    mentions = _mentions(document, raw.mentions)
    protected_fields: list[tuple[ExtractedField, str, str]] = []
    for item in education_items:
        protected_fields.append((item.institution, "organization", "institution"))
    for item in employment_items:
        protected_fields.append((item.organization, "organization", "institution"))
        protected_fields.append((item.original_title, "work_title", "unknown"))
    for item in publication_items:
        protected_fields.extend(((item.title, "work_title", "unknown"),
                                 (item.doi, "unique_identifier", "unknown"),
                                 (item.venue, "organization", "institution")))
        protected_fields.extend((author.name, "person_name",
                                 "applicant" if author.is_applicant else "coauthor")
                                for author in item.authors)
    existing = {(row.evidence.start, row.evidence.end, row.identifier_type): index
                for index, row in enumerate(mentions)}
    for field, identifier_type, role in protected_fields:
        if field.value is None or not field.evidence:
            continue
        evidence = field.evidence[0]
        key = (evidence.start, evidence.end, identifier_type)
        if key in existing:
            index = existing[key]
            mentions[index] = mentions[index].model_copy(update={"detector": "structured"})
            continue
        mentions.append(EntityMention(
            mention_id=stable_id("mention", f"{document.document_id}:{evidence.start}:"
                                 f"{evidence.end}:{identifier_type}"),
            identifier_type=identifier_type, person_role=role, text=str(field.value),
            model_confidence=field.model_confidence, detector="structured", evidence=evidence,
            grounded=True,
            local_entity_id=stable_id("local", f"{document.document_id}:{role}:"
                                      f"{str(field.value).casefold()}"),
        ))
        existing[key] = len(mentions) - 1
    mentions.sort(key=lambda row: (row.evidence.start, row.evidence.end))
    return CVExtraction(
        application_id=document.application_id, document_id=document.document_id,
        education=section_objects["education"], employment=section_objects["employment"],
        publications=section_objects["publications"],
        research_fields=[_field(document, field) for field in raw.research_fields],
        research_methods=[_field(document, field) for field in raw.research_methods],
        mentions=mentions, extraction_flags=sorted(set(flags)),
    )


def extract_cv(document: CanonicalDocument, backend: InferenceBackend,
               max_tokens: int, maximum_repairs: int,
               context_length: int = 32768, capture_raw_responses: bool = False,
               document_time_limit_seconds: float = 600.0,
               maximum_chunks: int = 40) -> tuple[CVExtraction, dict[str, Any]]:
    started = time.monotonic()
    inventory = section_inventory(document.text)
    # Dense publication lists expand substantially in the structured response. Keep CV
    # chunks bounded even when the model has a large input context so generation cannot
    # consume the entire output budget before closing the JSON object.
    cv_chunk_chars = max(1000, min(2000, int((context_length - max_tokens - 2048) * 2.5)))
    chunks = _chunks(document.text, cv_chunk_chars)
    if len(chunks) > maximum_chunks:
        raise InferenceError("semantic_document_complexity_limit_exceeded")
    call_count = input_tokens = output_tokens = 0
    inference_seconds = 0.0
    raw_responses: list[dict[str, Any]] = []
    raw: RawCV | None = None
    section_fallback_chunks = 0

    def collect(attempts: list[ModelResponse]) -> None:
        nonlocal call_count, input_tokens, output_tokens, inference_seconds
        call_count += len(attempts)
        input_tokens += sum(row.input_tokens or 0 for row in attempts)
        output_tokens += sum(row.output_tokens or 0 for row in attempts)
        inference_seconds += sum(row.latency_seconds for row in attempts)
        if capture_raw_responses:
            raw_responses.extend(row.payload for row in attempts)

    for offset, chunk in chunks:
        if time.monotonic() - started > document_time_limit_seconds:
            raise InferenceError("semantic_document_time_limit_exceeded")
        prompt = CV_PROMPT.format(inventory=json.dumps(inventory, sort_keys=True), text=chunk)
        try:
            validated, attempts = _validated_completion(
                backend, "cv", prompt, RawCV, max_tokens)
        except InferenceError as exc:
            if str(exc) != "model_output_truncated":
                raise
            validated, attempts = _section_specific_cv_chunk(backend, chunk, max_tokens)
            section_fallback_chunks += 1
        if time.monotonic() - started > document_time_limit_seconds:
            raise InferenceError("semantic_document_time_limit_exceeded")
        collect(attempts)
        shifted = RawCV.model_validate(_shift_offsets(validated.model_dump(), offset))
        raw = shifted if raw is None else _merge_raw_cv([raw, shifted])
        del attempts, validated, shifted, prompt, chunk
    if raw is None:
        raise InferenceError("semantic_document_empty")
    result = _parse_cv(document, raw, inventory)
    repairs = 0
    while len(chunks) == 1 and result.extraction_flags and repairs < maximum_repairs:
        issues = ",".join(result.extraction_flags)
        validated, attempts = _validated_completion(
            backend, "cv", REPAIR_PROMPT.format(issues=issues, text=document.text), RawCV, max_tokens)
        collect(attempts)
        candidate = _parse_cv(document, validated, inventory)
        repairs += 1
        if len(candidate.extraction_flags) < len(result.extraction_flags):
            result = candidate
        else:
            break
    return result, {"calls": call_count, "repairs": repairs,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "inference_seconds": inference_seconds,
                    "chunk_count": len(chunks),
                    "section_fallback_chunk_count": section_fallback_chunks,
                    "publication_batch_count": len(chunks) if section_fallback_chunks else 0,
                    "_raw_responses": raw_responses}


def extract_letter(document: CanonicalDocument, backend: InferenceBackend,
                   max_tokens: int, context_length: int = 32768,
                   capture_raw_responses: bool = False,
                   document_time_limit_seconds: float = 600.0,
                   maximum_chunks: int = 40) -> tuple[LetterExtraction, dict[str, Any]]:
    started = time.monotonic()
    call_count = input_tokens = output_tokens = 0
    inference_seconds = 0.0
    raw_responses: list[dict[str, Any]] = []
    raw: RawLetter | None = None
    letter_chunk_chars = max(8000, min(60000, int((context_length - max_tokens - 2048) * 2.5)))
    chunks = _chunks(document.text, letter_chunk_chars)
    if len(chunks) > maximum_chunks:
        raise InferenceError("semantic_document_complexity_limit_exceeded")
    for offset, chunk in chunks:
        if time.monotonic() - started > document_time_limit_seconds:
            raise InferenceError("semantic_document_time_limit_exceeded")
        validated, attempts = _validated_completion(
            backend, "letter", LETTER_PROMPT.format(text=chunk), RawLetter, max_tokens)
        if time.monotonic() - started > document_time_limit_seconds:
            raise InferenceError("semantic_document_time_limit_exceeded")
        call_count += len(attempts)
        input_tokens += sum(row.input_tokens or 0 for row in attempts)
        output_tokens += sum(row.output_tokens or 0 for row in attempts)
        inference_seconds += sum(row.latency_seconds for row in attempts)
        if capture_raw_responses:
            raw_responses.extend(row.payload for row in attempts)
        shifted = RawLetter.model_validate(_shift_offsets(validated.model_dump(), offset))
        raw = shifted if raw is None else _merge_raw_letters([raw, shifted])
        del attempts, validated, shifted, chunk
    if raw is None:
        raise InferenceError("semantic_document_empty")
    mentions = _mentions(document, raw.mentions)
    mention_by_start = {mention.evidence.start: mention for mention in mentions}
    relationships: list[ProposedRelationship] = []
    for row in raw.relationships:
        source = mention_by_start.get(row.source_start)
        target = mention_by_start.get(row.target_start)
        if source and target and row.relationship_type in {
            "wrote_recommendation_for", "listed_as_reference_by", "educated_at",
            "worked_at", "authored", "published_in",
        }:
            relationships.append(ProposedRelationship(
                relationship_type=row.relationship_type,
                source_mention_id=source.mention_id,
                target_mention_id=target.mention_id,
                model_confidence=row.model_confidence,
                evidence=[source.evidence, target.evidence],
            ))
    result = LetterExtraction(
        application_id=document.application_id, document_id=document.document_id,
        mentions=mentions, relationships=relationships,
        extraction_status=_status(raw.status), model_confidence=raw.model_confidence,
    )
    return result, {"calls": call_count, "repairs": 0,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "inference_seconds": inference_seconds,
                    "chunk_count": len(chunks),
                    "_raw_responses": raw_responses}
