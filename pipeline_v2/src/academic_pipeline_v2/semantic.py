from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from . import SCHEMA_VERSION
from .cv_candidates import CVCandidate, batch_candidates, generate_cv_candidates
from .detectors import deterministic_spans, section_inventory
from .errors import InferenceError
from .extraction import page_for_offset, text_hash
from .inference import InferenceBackend
from .models import (
    CVExtraction, CandidateCoverage, CanonicalDocument, EducationItem, EducationSection, EmploymentItem,
    EmploymentSection, EntityMention, EvidenceSpan, ExtractedField, LetterExtraction,
    ModelResponse, ProposedRelationship, PublicationAuthor, PublicationItem,
    PublicationSection, ValueStatus,
)
from .prompts import LETTER_PROMPT
from .util import atomic_json, fingerprint, read_json, stable_id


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
    candidate_id: str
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
    candidate_id: str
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
    candidate_id: str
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


class RawSectionHeader(RawModel):
    status: Literal["found", "not_found", "uncertain", "model_failed"]
    model_confidence: float | None = Field(ge=0, le=1)
    not_found_reason: str | None = None

    @model_validator(mode="after")
    def confidence_matches_status(self) -> "RawSectionHeader":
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


def _entry_bounded_chunks(text: str, maximum_chars: int,
                          maximum_entries: int) -> list[tuple[int, str]]:
    """Bound list-heavy CV batches by characters and nonblank source rows."""
    rows: list[tuple[int, str]] = []
    start = cursor = entries = 0
    for line in text.splitlines(keepends=True):
        next_cursor = cursor + len(line)
        if line.strip():
            entries += 1
        if cursor > start and (next_cursor - start > maximum_chars
                               or entries > maximum_entries):
            rows.append((start, text[start:cursor]))
            start = cursor
            entries = 1 if line.strip() else 0
        cursor = next_cursor
    if start < len(text):
        rows.append((start, text[start:]))
    return rows or [(0, text)]


CV_SECTION_HEADINGS = {
    "education": re.compile(r"(?i)^\s*(education|academic training|degrees?)\s*:?[ \t]*$"),
    "employment": re.compile(
        r"(?i)^\s*(employment|professional experience|academic (appointments?|positions?)|"
        r"appointments?|positions?)\s*:?[ \t]*$"),
    "publications": re.compile(
        r"(?i)^\s*(publications?|published papers?|working papers?|research papers?|"
        r"books? and chapters?)\s*:?[ \t]*$"),
    "research": re.compile(
        r"(?i)^\s*(research (interests?|fields?|methods?)|fields? and methods?)\s*:?[ \t]*$"),
}


def _cv_section_ranges(text: str) -> list[tuple[str, int, str]]:
    """Return known heading ranges; any short all-caps heading closes a range."""
    lines = text.splitlines(keepends=True)
    offsets: list[int] = []
    cursor = 0
    for line in lines:
        offsets.append(cursor)
        cursor += len(line)
    headings: list[tuple[int, str | None]] = []
    for index, line in enumerate(lines):
        stripped = line.strip()
        section = next((name for name, pattern in CV_SECTION_HEADINGS.items()
                        if pattern.match(stripped)), None)
        generic = bool(stripped and len(stripped) <= 80 and
                       re.fullmatch(r"[A-Z0-9 &/(),.\-]+", stripped) and
                       any(character.isalpha() for character in stripped))
        if section or generic:
            headings.append((index, section))
    result: list[tuple[str, int, str]] = []
    for position, (line_index, section) in enumerate(headings):
        if section is None:
            continue
        end_index = headings[position + 1][0] if position + 1 < len(headings) else len(lines)
        start = offsets[line_index]
        end = offsets[end_index] if end_index < len(offsets) else len(text)
        if text[start:end].strip():
            result.append((section, start, text[start:end]))
    return result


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
        raw_items = [item for source in sources for item in source.items]
        items = []
        seen: set[str] = set()
        for item in raw_items:
            key = fingerprint({"start": item.start, "end": item.end,
                               "payload": item.model_dump(mode="json", exclude={"model_confidence"})})
            if key not in seen:
                seen.add(key)
                items.append(item)
        found = next((source for source in sources if source.status == "found"), None)
        failed = next((source for source in sources if source.status == "model_failed"), None)
        # Select confidence from the status that we actually emit.  Previously an
        # empty found chunk followed by a failed chunk produced model_failed with
        # the found chunk's non-null confidence, violating the section contract and
        # discarding the entire CV during consolidation.
        if items:
            merged_status = "found"
            confidence_source = found or next(
                (source for source in sources if source.model_confidence is not None), None)
            merged_confidence = (confidence_source.model_confidence
                                 if confidence_source is not None
                                 else items[0].model_confidence)
        elif failed:
            merged_status = "model_failed"
            merged_confidence = None
        else:
            merged_status = "not_found"
            confidence_source = found or (sources[0] if sources else None)
            merged_confidence = (confidence_source.model_confidence
                                 if confidence_source is not None else None)
        sections[name] = classes[name](
            status=merged_status,
            model_confidence=merged_confidence,
            not_found_reason=None if items else f"No {name} items found across chunks",
            items=items,
        )
    return RawCV(
        sections=RawSections.model_validate(sections),
        research_fields=[item for chunk in chunks for item in chunk.research_fields],
        research_methods=[item for chunk in chunks for item in chunk.research_methods],
        mentions=[item for chunk in chunks for item in chunk.mentions],
    )


def _filter_batch_candidate_links(
        raw: RawCV, selected: set[str], candidate_ids: tuple[str, ...],
        candidate_by_id: dict[str, Any]) -> tuple[RawCV, list[dict[str, Any]]]:
    allowed = set(candidate_ids)
    rejected: list[dict[str, Any]] = []
    updates: dict[str, Any] = {}
    for section_name in selected & {"education", "employment", "publications"}:
        section = getattr(raw.sections, section_name)
        valid = []
        for index, item in enumerate(section.items):
            candidate = candidate_by_id.get(item.candidate_id)
            if (candidate is None or item.candidate_id not in allowed
                    or candidate.section != section_name):
                rejected.append({
                    "scope": "item", "section": section_name, "index": index,
                    "candidate_id": item.candidate_id,
                    "error_code": "unknown_or_out_of_batch_candidate_id",
                })
                continue
            valid.append(item.model_copy(update={"start": candidate.start,
                                                 "end": candidate.end}))
        updates[section_name] = section.model_copy(update={"items": valid})
    sections = raw.sections.model_copy(update=updates)
    return raw.model_copy(update={"sections": sections}), rejected


def _section_prompt(section: str, text: str,
                    candidate_manifest: list[dict[str, Any]] | None = None) -> str:
    controlled = {
        "employment": (
            "job_category must be one of academic_faculty, academic_staff, research, teaching, "
            "administration, industry, government, nonprofit, student, postdoctoral, other. "
            "position_type must be one of faculty, staff, research, teaching, administrative, "
            "postdoctoral, student, industry, government, nonprofit, other. Always copy the exact "
            "source job title separately into original_title."
        ),
        "publications": (
            "publication_type must be one of journal_article, conference_paper, book, "
            "book_chapter, working_paper, preprint, report, thesis, dissertation, review, "
            "editorial, other."
        ),
        "education": (
            "Copy the exact source degree into degree_type; normalization is performed later."
        ),
    }.get(section, "")
    candidate_instruction = ""
    if candidate_manifest is not None:
        candidate_instruction = (
            " Every emitted item must contain exactly one candidate_id from "
            "CANDIDATE_MANIFEST_JSON. Offsets must be inside that candidate's start/end "
            "bounds. Do not emit an item for an unknown candidate."
        )
    prompt = (
        f"TASK=cv_{section}_extraction\n"
        f"Extract only {section} data supported by this CV text. "
        f"{controlled}{candidate_instruction} "
        "Keep mentions empty in section extraction; identifying mentions are handled by a "
        "separate document pass. Prefer complete candidate items over mention records. "
        "Use exact offsets relative to SOURCE_TEXT. Return a compact, complete object matching "
        "the supplied schema; do not return other CV sections.\n"
    )
    if candidate_manifest is not None:
        prompt += "CANDIDATE_MANIFEST_JSON:\n" + json.dumps(
            candidate_manifest, separators=(",", ":")) + "\n"
    return prompt + "\nSOURCE_TEXT:\n" + text


def _cached_completion(cache_dir: Path | None, cache_name: str, cache_key: str,
                       backend: InferenceBackend, task: str, prompt: str,
                       contract: type[RawModel], max_tokens: int) -> tuple[RawModel, list[Any]]:
    path = cache_dir / f"{cache_name}.json" if cache_dir else None
    if path and path.exists():
        payload = read_json(path)
        if payload.get("fingerprint") == cache_key:
            return contract.model_validate(payload["payload"]), []
    result, attempts = _validated_completion(backend, task, prompt, contract, max_tokens)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path, {"fingerprint": cache_key,
                           "payload": result.model_dump(mode="json")}, 0o600)
    return result, attempts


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


def _isolated_section_completion(
        backend: InferenceBackend, task: str, prompt: str,
        payload_contract: type[RawModel], section_contract: type[RawModel],
        item_contract: type[RawModel], max_tokens: int) -> tuple[RawModel, list[Any], list[dict[str, Any]]]:
    """Decode a section envelope while isolating malformed sibling items.

    The strict payload schema is still supplied to constrained generation. The
    envelope and section metadata are validated independently; each item and
    mention is then validated on its own so one malformed item cannot discard a
    valid sibling or a completed section.
    """
    responses: list[Any] = []
    request = prompt
    for attempt in range(3):
        response = backend.complete(task, request, payload_contract.model_json_schema(), max_tokens)
        responses.append(response)
        payload = response.payload
        try:
            if not isinstance(payload, dict) or not isinstance(payload.get("section"), dict):
                raise ValueError("invalid_section_envelope")
            allowed_top = {"section", "mentions"}
            if set(payload) - allowed_top:
                raise ValueError("unexpected_section_envelope_field")
            section_payload = dict(payload["section"])
            raw_items = section_payload.pop("items", [])
            if not isinstance(raw_items, list):
                raise ValueError("invalid_section_items")
            header = RawSectionHeader.model_validate(section_payload)
            raw_mentions = payload.get("mentions", [])
            if not isinstance(raw_mentions, list):
                raise ValueError("invalid_section_mentions")
        except (ValidationError, ValueError) as exc:
            if attempt == 2:
                raise InferenceError("invalid_section_envelope") from exc
            request = prompt + (
                "\nVALIDATION_CORRECTION: Return one complete schema-valid section envelope. "
                "Do not add prose or fields outside section and mentions."
            )
            continue

        rejected: list[dict[str, Any]] = []
        valid_items: list[RawModel] = []
        for index, item in enumerate(raw_items):
            try:
                valid_items.append(item_contract.model_validate(item))
            except ValidationError as exc:
                candidate_id = item.get("candidate_id") if isinstance(item, dict) else None
                rejected.append({
                    "scope": "item", "index": index,
                    "candidate_id": candidate_id if isinstance(candidate_id, str) else None,
                    "error_code": "invalid_section_item",
                    "issues": [{"location": [str(part) for part in row["loc"]],
                                "type": row["type"]}
                               for row in exc.errors(include_url=False, include_context=False,
                                                     include_input=False)],
                })
        valid_mentions: list[RawMention] = []
        for index, mention in enumerate(raw_mentions):
            try:
                valid_mentions.append(RawMention.model_validate(mention))
            except ValidationError:
                rejected.append({"scope": "mention", "index": index,
                                 "error_code": "invalid_section_mention"})
        section = section_contract.model_validate({
            **header.model_dump(mode="json"), "items": [
                item.model_dump(mode="json") for item in valid_items],
        })
        return payload_contract.model_validate({
            "section": section.model_dump(mode="json"),
            "mentions": [row.model_dump(mode="json") for row in valid_mentions],
        }), responses, rejected
    raise RuntimeError("unreachable_section_validation_loop")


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


def _normalized_position(text: str, expected: str, lower: int,
                         upper: int) -> tuple[int, int] | None:
    """Find one punctuation/spacing-insensitive value inside immutable bounds.

    The returned offsets always reference the original canonical text.  This is
    deliberately narrower than fuzzy matching: characters must agree after NFKC,
    case folding, and collapsing non-alphanumeric runs, and the match must be unique.
    """
    def normalized(value: str) -> tuple[str, list[int]]:
        output: list[str] = []
        positions: list[int] = []
        pending_separator: int | None = None
        for index, character in enumerate(value):
            folded = unicodedata.normalize("NFKC", character).casefold()
            for token in folded:
                if token.isalnum():
                    if pending_separator is not None and output and output[-1] != " ":
                        output.append(" ")
                        positions.append(pending_separator)
                    pending_separator = None
                    output.append(token)
                    positions.append(index)
                elif output and (token.isspace() or token in "-/:,;–—"):
                    pending_separator = index
        return "".join(output).strip(), positions

    if not (0 <= lower < upper <= len(text)):
        return None
    haystack, mapping = normalized(text[lower:upper])
    needle, _ = normalized(expected)
    if not needle or len(needle) < 2:
        return None
    matches = [match.start() for match in re.finditer(re.escape(needle), haystack)]
    if len(matches) != 1:
        return None
    start_index = matches[0]
    end_index = start_index + len(needle) - 1
    if start_index >= len(mapping) or end_index >= len(mapping):
        return None
    start = lower + mapping[start_index]
    end = lower + mapping[end_index] + 1
    return start, end


def _evidence(document: CanonicalDocument, start: int | None, end: int | None,
              expected: str | None = None,
              bounds: tuple[int | None, int | None] | None = None) -> tuple[
                  list[EvidenceSpan], list[str]]:
    flags: list[str] = []
    direct_valid = (start is not None and end is not None and 0 <= start < end <= len(document.text))
    if direct_valid and bounds is not None:
        lower, upper = bounds
        direct_valid = bool(isinstance(lower, int) and isinstance(upper, int)
                            and lower <= start < end <= upper)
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
                normalized_match = (_normalized_position(document.text, expected, lower, upper)
                                    if valid_bounds else None)
                if normalized_match is None:
                    return [], ["ungrounded_value"]
                start, end = normalized_match
                flags.append("offset_recovered_by_bounded_normalized_match")
        else:
            return [], ["missing_evidence"]
    source = document.text[start:end]
    if expected and source.casefold() != expected.casefold():
        # The mismatch is acceptable only when it was recovered by the explicit
        # bounded normalized path above; otherwise retain the strict exact policy.
        if "offset_recovered_by_bounded_normalized_match" not in flags:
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
            value = None
    elif derived:
        flags.append("controlled_or_derived_value")
    null_reason = None
    if value is None:
        null_reason = {
            ValueStatus.NOT_FOUND: "source_absent",
            ValueStatus.NOT_APPLICABLE: "not_applicable",
            ValueStatus.MODEL_FAILED: "model_failed",
            ValueStatus.UNCERTAIN: "ungrounded_value_rejected",
        }.get(status, "source_absent")
    return ExtractedField(value=value, status=status, model_confidence=raw.model_confidence,
                          evidence=evidence, validation_flags=flags,
                          confidence_source="derived" if derived else "model",
                          null_reason=null_reason)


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
              inventory: dict[str, dict[str, int | bool]],
              candidate_by_id: dict[str, Any]) -> CVExtraction:
    flags: list[str] = []
    sections = raw.sections

    education_items: list[EducationItem] = []
    for index, item in enumerate(sections.education.items):
        candidate = candidate_by_id[item.candidate_id]
        bounds = (candidate.start, candidate.end)
        education_items.append(EducationItem(
            item_id=stable_id("education", f"{document.document_id}:{index}:{item.start}"),
            candidate_id=item.candidate_id,
            degree_type=_field(document, item.degree_type, bounds=bounds),
            field=_field(document, item.field, bounds=bounds),
            institution=_field(document, item.institution, bounds=bounds),
            start_year=_field(document, item.start_year, bounds=bounds),
            end_year=_field(document, item.end_year, bounds=bounds),
            graduation_year=_field(document, item.graduation_year, bounds=bounds),
            item_model_confidence=item.model_confidence,
            evidence=_item_evidence(document, candidate.start, candidate.end),
        ))
    employment_items: list[EmploymentItem] = []
    for index, item in enumerate(sections.employment.items):
        candidate = candidate_by_id[item.candidate_id]
        bounds = (candidate.start, candidate.end)
        employment_items.append(EmploymentItem(
            item_id=stable_id("employment", f"{document.document_id}:{index}:{item.start}"),
            candidate_id=item.candidate_id,
            organization=_field(document, item.organization, bounds=bounds),
            original_title=_field(document, item.original_title, bounds=bounds),
            job_category=_field(document, item.job_category, derived=True),
            position_type=_field(document, item.position_type, derived=True),
            start_date=_field(document, item.start_date, bounds=bounds),
            end_date=_field(document, item.end_date, bounds=bounds),
            item_model_confidence=item.model_confidence,
            evidence=_item_evidence(document, candidate.start, candidate.end),
        ))
    publication_items: list[PublicationItem] = []
    for index, item in enumerate(sections.publications.items):
        candidate = candidate_by_id[item.candidate_id]
        bounds = (candidate.start, candidate.end)
        publication_items.append(PublicationItem(
            item_id=stable_id("publication", f"{document.document_id}:{index}:{item.start}"),
            candidate_id=item.candidate_id,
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
            evidence=_item_evidence(document, candidate.start, candidate.end),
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


def _evidence_supported_items(result: CVExtraction) -> tuple[CVExtraction, list[dict[str, str]]]:
    """Keep only items with candidate evidence and at least one verified core field."""
    core_fields = {
        "education": ("institution", "degree_type", "field"),
        "employment": ("organization", "original_title"),
        "publications": ("title",),
    }
    updates: dict[str, Any] = {}
    rejected: list[dict[str, str]] = []
    flags = list(result.extraction_flags)
    for section_name, fields in core_fields.items():
        section = getattr(result, section_name)
        valid = []
        for item in section.items:
            supported = bool(item.evidence) and any(
                bool(getattr(item, field).evidence) for field in fields)
            if supported:
                valid.append(item)
            else:
                rejected.append({"section": section_name,
                                 "candidate_id": item.candidate_id,
                                 "error_code": "unsupported_field_evidence"})
        if len(valid) != len(section.items):
            section_flags = sorted(set(section.validation_flags
                                       + ["unsupported_item_evidence_rejected"]))
            updates[section_name] = section.model_copy(
                update={"items": valid, "validation_flags": section_flags})
            flags.append(f"{section_name}:unsupported_item_evidence_rejected")
    if updates:
        result = result.model_copy(update={**updates, "extraction_flags": sorted(set(flags))})
    return result, rejected


def _item_fully_grounded(section_name: str, item: Any) -> bool:
    source_fields = {
        "education": ("institution", "degree_type", "field", "start_year", "end_year",
                      "graduation_year"),
        "employment": ("organization", "original_title", "start_date", "end_date"),
        "publications": ("title", "doi", "year", "venue"),
    }[section_name]
    fields = [getattr(item, name) for name in source_fields]
    if section_name == "publications":
        fields.extend(author.name for author in item.authors)
    found = [field for field in fields if field.status == ValueStatus.FOUND]
    return bool(item.evidence and found and all(field.evidence for field in found))


def extract_cv(document: CanonicalDocument, backend: InferenceBackend,
               max_tokens: int, maximum_repairs: int,
               context_length: int = 32768, capture_raw_responses: bool = False,
               document_time_limit_seconds: float = 600.0,
               maximum_chunks: int = 100, publication_batch_characters: int = 12000,
               publication_batch_entries: int = 20,
               part_cache_dir: Path | None = None,
               cache_fingerprint: str = "") -> tuple[CVExtraction, dict[str, Any]]:
    started = time.monotonic()
    inventory = section_inventory(document.text)
    candidates = generate_cv_candidates(document.document_id, document.text)
    ranges = _cv_section_ranges(document.text)
    represented = {row.section for row in candidates}
    # Candidate discovery remains an evaluated component, not a recall oracle.
    # A heading-bounded fallback candidate lets the interpreter recover entries
    # that line heuristics missed while retaining immutable document evidence.
    for section_name, start, text in ranges:
        end = start + len(text)
        if (section_name in {"education", "employment", "publications"}
                and section_name not in represented and start < end):
            candidates.append(CVCandidate(
                candidate_id=stable_id(
                    "cvcandidate", f"{document.document_id}:{section_name}:{start}:{end}"),
                section=section_name, start=start, end=end,
                boundary_quality="uncertain", signals=("section_region_fallback",),
            ))
            represented.add(section_name)
    candidates.sort(key=lambda row: (row.start, row.end, row.section))
    candidate_by_id = {row.candidate_id: row for row in candidates}
    candidate_records = {row.candidate_id: row.public_record() for row in candidates}
    for section_name in ("education", "employment", "publications"):
        inventory.setdefault(section_name, {})["candidate_entry_count"] = sum(
            row.section == section_name for row in candidates)
    # Dense publication lists expand substantially in the structured response. Keep CV
    # chunks bounded even when the model has a large input context so generation cannot
    # consume the entire output budget before closing the JSON object.
    cv_chunk_chars = max(2000, min(publication_batch_characters,
                                  int((context_length - max_tokens - 2048) * 2.5)))
    work: list[tuple[int, str, set[str], tuple[str, ...]]] = []
    if ranges:
        for section in ("education", "employment", "publications"):
            section_candidates = [row for row in candidates if row.section == section]
            batch_entries = min(publication_batch_entries, 8) if section == "publications" else 4
            for offset, chunk, candidate_ids in batch_candidates(
                    section_candidates, document.text, batch_entries, cv_chunk_chars):
                work.append((offset, chunk, {section}, candidate_ids))
            # A heading-positive region with no generated entry still receives one bounded
            # interpretation pass. This prevents candidate-generation misses from becoming
            # false `not_found` sections.
            if not section_candidates:
                for range_section, section_offset, section_text in ranges:
                    if range_section != section:
                        continue
                    for local_offset, chunk in _chunks(section_text, cv_chunk_chars):
                        work.append((section_offset + local_offset, chunk, {section}, ()))
        # Contact details and research descriptors often live outside formal sections.
        # One bounded research/mention pass preserves those signals without invoking
        # every semantic contract over the whole CV.
        for offset, chunk in _chunks(document.text, max(cv_chunk_chars, 16000)):
            work.append((offset, chunk, {"research"}, ()))
    else:
        for section in ("education", "employment", "publications"):
            section_candidates = [row for row in candidates if row.section == section]
            batch_entries = min(publication_batch_entries, 8) if section == "publications" else 4
            for offset, chunk, candidate_ids in batch_candidates(
                    section_candidates, document.text, batch_entries, cv_chunk_chars):
                work.append((offset, chunk, {section}, candidate_ids))
        if not candidates:
            work = [(offset, chunk, {"education", "employment", "publications", "research"}, ())
                    for offset, chunk in _entry_bounded_chunks(
                        document.text, cv_chunk_chars, min(publication_batch_entries, 8))]
        else:
            for offset, chunk in _chunks(document.text, max(cv_chunk_chars, 16000)):
                work.append((offset, chunk, {"research"}, ()))
    if len(work) > maximum_chunks:
        raise InferenceError("semantic_document_complexity_limit_exceeded")
    call_count = input_tokens = output_tokens = 0
    inference_seconds = 0.0
    raw_responses: list[dict[str, Any]] = []
    raw: RawCV | None = None
    section_fallback_chunks = 0
    successful_chunks = 0
    failed_candidate_ids: set[str] = set()
    failure_codes: list[str] = []
    rejected_items: list[dict[str, Any]] = []

    def collect(attempts: list[ModelResponse]) -> None:
        nonlocal call_count, input_tokens, output_tokens, inference_seconds
        call_count += len(attempts)
        input_tokens += sum(row.input_tokens or 0 for row in attempts)
        output_tokens += sum(row.output_tokens or 0 for row in attempts)
        inference_seconds += sum(row.latency_seconds for row in attempts)
        if capture_raw_responses:
            raw_responses.extend(row.payload for row in attempts)

    def extract_chunk(offset: int, chunk: str, index: int, pass_number: int = 1,
                      selected: set[str] | None = None,
                      candidate_ids: tuple[str, ...] = ()) -> RawCV:
        nonlocal section_fallback_chunks
        if time.monotonic() - started > document_time_limit_seconds:
            raise InferenceError("semantic_document_time_limit_exceeded")
        selected = selected or {"education", "employment", "publications", "research"}
        contracts = {
            "education": (RawEducationPayload, RawEducationSection, RawEducation,
                          min(max_tokens, 4096)),
            "employment": (RawEmploymentPayload, RawEmploymentSection, RawEmployment,
                           min(max_tokens, 4096)),
            "publications": (RawPublicationPayload, RawPublicationSection, RawPublication,
                             min(max_tokens, 8192)),
            "research": (RawResearchPayload, min(max_tokens, 4096)),
        }
        values: dict[str, Any] = {}
        all_attempts: list[Any] = []
        for section, contract_spec in contracts.items():
            if section not in selected:
                continue
            contract = contract_spec[0]
            token_limit = contract_spec[-1]
            manifest = [{
                "candidate_id": candidate_id,
                "section": candidate_by_id[candidate_id].section,
                "start": candidate_by_id[candidate_id].start - offset,
                "end": candidate_by_id[candidate_id].end - offset,
            } for candidate_id in candidate_ids if candidate_id in candidate_by_id]
            prompt = _section_prompt(
                "research fields and methods" if section == "research" else section, chunk,
                manifest if section != "research" else None)
            if pass_number == 2:
                prompt += "\nCOVERAGE_REPAIR: Return only grounded entries or fields omitted by pass 1."
            key = fingerprint([cache_fingerprint, section, index, pass_number, chunk])
            if section == "research":
                value, attempts = _cached_completion(
                    part_cache_dir, f"chunk_{index:04d}_{section}_pass_{pass_number}", key,
                    backend, f"cv_{section}", prompt, contract, token_limit)
            else:
                cache_path = (part_cache_dir /
                              f"chunk_{index:04d}_{section}_pass_{pass_number}.json"
                              if part_cache_dir else None)
                cached_payload = read_json(cache_path) if cache_path and cache_path.exists() else None
                if cached_payload and cached_payload.get("fingerprint") == key:
                    value = contract.model_validate(cached_payload["payload"])
                    attempts = []
                    rejected = cached_payload.get("rejected_items", [])
                else:
                    value, attempts, rejected = _isolated_section_completion(
                        backend, f"cv_{section}", prompt, contract, contract_spec[1],
                        contract_spec[2], token_limit)
                    if cache_path:
                        cache_path.parent.mkdir(parents=True, exist_ok=True)
                        atomic_json(cache_path, {
                            "fingerprint": key,
                            "payload": value.model_dump(mode="json"),
                            "rejected_items": rejected,
                        }, 0o600)
                for row in rejected:
                    rejected_items.append({**row, "section": section, "batch_index": index})
            values[section] = value
            all_attempts.extend(attempts)
        collect(all_attempts)
        section_fallback_chunks += 1
        empty_confidence = 0.99
        education = values.get("education") or RawEducationPayload(
            section=RawEducationSection(status="not_found", model_confidence=empty_confidence,
                                        not_found_reason="not requested"))
        employment = values.get("employment") or RawEmploymentPayload(
            section=RawEmploymentSection(status="not_found", model_confidence=empty_confidence,
                                         not_found_reason="not requested"))
        publications = values.get("publications") or RawPublicationPayload(
            section=RawPublicationSection(status="not_found", model_confidence=empty_confidence,
                                          not_found_reason="not requested"))
        research = values.get("research") or RawResearchPayload()
        validated = RawCV(
            sections=RawSections(education=education.section, employment=employment.section,
                                 publications=publications.section),
            research_fields=research.research_fields,
            research_methods=research.research_methods,
            mentions=(education.mentions + employment.mentions + publications.mentions
                      + research.mentions),
        )
        if time.monotonic() - started > document_time_limit_seconds:
            raise InferenceError("semantic_document_time_limit_exceeded")
        shifted = RawCV.model_validate(_shift_offsets(validated.model_dump(), offset))
        shifted, link_rejections = _filter_batch_candidate_links(
            shifted, selected, candidate_ids, candidate_by_id)
        rejected_items.extend({**row, "batch_index": index} for row in link_rejections)
        return shifted

    for index, (offset, chunk, selected, candidate_ids) in enumerate(work):
        try:
            shifted = extract_chunk(offset, chunk, index, selected=selected,
                                    candidate_ids=candidate_ids)
        except Exception as exc:
            code = str(exc) if isinstance(exc, InferenceError) else type(exc).__name__
            failure_codes.append(code)
            failed_candidate_ids.update(candidate_ids)
            for candidate_id in candidate_ids:
                candidate_records[candidate_id]["disposition"] = "interpretation_failure"
                candidate_records[candidate_id]["failure_code"] = code
            LOG.warning("CV batch failed document_id=%s sections=%s candidate_count=%d code=%s",
                        document.document_id, ",".join(sorted(selected)), len(candidate_ids), code)
            continue
        try:
            raw = shifted if raw is None else _merge_raw_cv([raw, shifted])
            successful_chunks += 1
        except ValidationError:
            # A malformed status/confidence combination in one batch must not
            # invalidate already completed sections or sibling batches.
            failure_codes.append("cv_batch_consolidation_validation_failed")
            failed_candidate_ids.update(candidate_ids)
            for candidate_id in candidate_ids:
                candidate_records[candidate_id]["disposition"] = "interpretation_failure"
                candidate_records[candidate_id]["failure_code"] = \
                    "cv_batch_consolidation_validation_failed"
            LOG.warning("CV batch consolidation rejected document_id=%s sections=%s "
                        "candidate_count=%d code=%s", document.document_id,
                        ",".join(sorted(selected)), len(candidate_ids),
                        "cv_batch_consolidation_validation_failed")
        del shifted, chunk
    if raw is None:
        raise InferenceError(failure_codes[0] if failure_codes else "semantic_document_empty")
    result = _parse_cv(document, raw, inventory, candidate_by_id)
    result, evidence_rejections = _evidence_supported_items(result)
    rejected_items.extend(evidence_rejections)
    repairs = 0
    while result.extraction_flags and repairs < min(1, maximum_repairs):
        affected = {flag.split(":", 1)[0] for flag in result.extraction_flags}
        selected = {"research" if name == "research" else name for name in affected}
        repair_raw: RawCV | None = None
        unresolved_ids: set[str] = set(failed_candidate_ids)
        for row in candidates:
            section = getattr(result, row.section)
            if not any(any(ev.start < row.end and ev.end > row.start for ev in item.evidence)
                       for item in section.items):
                unresolved_ids.add(row.candidate_id)
        for index, (offset, chunk, scheduled, candidate_ids) in enumerate(work):
            requested = scheduled & selected
            if not requested:
                continue
            if candidate_ids and not unresolved_ids.intersection(candidate_ids):
                continue
            try:
                repaired_chunk = extract_chunk(offset, chunk, index, 2, requested,
                                               candidate_ids=candidate_ids)
            except Exception as exc:
                code = str(exc) if isinstance(exc, InferenceError) else type(exc).__name__
                failure_codes.append(code)
                continue
            try:
                repair_raw = repaired_chunk if repair_raw is None else _merge_raw_cv(
                    [repair_raw, repaired_chunk])
            except ValidationError:
                failure_codes.append("cv_repair_batch_consolidation_validation_failed")
                continue
        try:
            candidate_raw = _merge_raw_cv([raw, repair_raw]) if repair_raw else raw
        except ValidationError:
            failure_codes.append("cv_repair_consolidation_validation_failed")
            candidate_raw = raw
        candidate = _parse_cv(document, candidate_raw, inventory, candidate_by_id)
        candidate, repair_rejections = _evidence_supported_items(candidate)
        rejected_items.extend(repair_rejections)
        repairs += 1
        if len(candidate.extraction_flags) < len(result.extraction_flags):
            result = candidate
        else:
            break
    coverage: dict[str, CandidateCoverage] = {}
    rejected_candidate_ids = {
        row.get("candidate_id") for row in rejected_items
        if row.get("candidate_id") in candidate_by_id
    }
    for section_name in ("education", "employment", "publications"):
        section_candidates = [row for row in candidates if row.section == section_name]
        section = getattr(result, section_name)
        linked_items = [item for item in section.items
                        if item.candidate_id in candidate_by_id]
        grounded_items = sum(_item_fully_grounded(section_name, item)
                             for item in linked_items)
        accepted_candidate_ids = {item.candidate_id for item in linked_items}
        for row in section_candidates:
            if row.candidate_id in accepted_candidate_ids:
                candidate_records[row.candidate_id]["disposition"] = "accepted_item"
            elif (row.candidate_id in failed_candidate_ids
                  or row.candidate_id in rejected_candidate_ids):
                candidate_records[row.candidate_id]["disposition"] = "interpretation_failure"
                if row.candidate_id in rejected_candidate_ids:
                    candidate_records[row.candidate_id]["failure_code"] = next(
                        (item["error_code"] for item in rejected_items
                         if item.get("candidate_id") == row.candidate_id),
                        "invalid_section_item")
            else:
                disposition = "non_item" if row.boundary_quality == "uncertain" else "unresolved"
                candidate_records[row.candidate_id]["disposition"] = disposition
        non_items = sum(candidate_records[row.candidate_id]["disposition"] == "non_item"
                        for row in section_candidates)
        failed_rows = sum(candidate_records[row.candidate_id]["disposition"] ==
                          "interpretation_failure" for row in section_candidates)
        unresolved = sum(candidate_records[row.candidate_id]["disposition"] == "unresolved"
                         for row in section_candidates)
        coverage[section_name] = CandidateCoverage(
            candidate_count=len(section_candidates),
            attempted_count=len(section_candidates),
            accepted_candidate_count=len(accepted_candidate_ids),
            emitted_item_count=len(section.items),
            candidate_linked_item_count=len(linked_items),
            accepted_item_count=len(accepted_candidate_ids),
            grounded_item_count=grounded_items,
            non_item_count=non_items,
            unresolved_count=unresolved,
            failed_count=failed_rows,
        )
        if unresolved or failed_rows:
            flag = f"{section_name}:candidate_accounting_incomplete"
            if flag not in result.extraction_flags:
                result.extraction_flags.append(flag)
            if section.status == ValueStatus.NOT_FOUND:
                updated_section = section.model_copy(update={
                    "status": ValueStatus.UNCERTAIN,
                    "not_found_reason": "Candidate evidence remains unresolved",
                    "validation_flags": sorted(set(
                        section.validation_flags + ["candidate_accounting_incomplete"])),
                })
                result = result.model_copy(update={section_name: updated_section})
    result = result.model_copy(update={
        "candidate_coverage": coverage,
        "extraction_flags": sorted(set(result.extraction_flags)),
    })
    return result, {"calls": call_count, "repairs": repairs,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "inference_seconds": inference_seconds,
                    "chunk_count": len(work),
                    "successful_chunk_count": successful_chunks,
                    "failed_chunk_count": len(failure_codes),
                    "section_fallback_chunk_count": section_fallback_chunks,
                    "publication_batch_count": sum(
                        "publications" in selected for _, _, selected, _ in work),
                    "candidate_count": len(candidates),
                    "rejected_item_count": len(rejected_items),
                    "rejected_items": rejected_items,
                    "_candidate_ledger": list(candidate_records.values()),
                    "_raw_responses": raw_responses}


def extract_letter(document: CanonicalDocument, backend: InferenceBackend,
                   max_tokens: int, context_length: int = 32768,
                   capture_raw_responses: bool = False,
                   document_time_limit_seconds: float = 600.0,
                   maximum_chunks: int = 100, letter_chunk_characters: int = 16000,
                   part_cache_dir: Path | None = None,
                   cache_fingerprint: str = "") -> tuple[LetterExtraction, dict[str, Any]]:
    started = time.monotonic()
    call_count = input_tokens = output_tokens = 0
    inference_seconds = 0.0
    raw_responses: list[dict[str, Any]] = []
    raw: RawLetter | None = None
    letter_chunk_chars = max(2000, min(letter_chunk_characters,
                                      int((context_length - max_tokens - 2048) * 2.5)))
    chunks = _chunks(document.text, letter_chunk_chars)
    if len(chunks) > maximum_chunks:
        raise InferenceError("semantic_document_complexity_limit_exceeded")
    for index, (offset, chunk) in enumerate(chunks):
        if time.monotonic() - started > document_time_limit_seconds:
            raise InferenceError("semantic_document_time_limit_exceeded")
        prompt = LETTER_PROMPT.format(text=chunk)
        key = fingerprint([cache_fingerprint, "letter", index, chunk])
        validated, attempts = _cached_completion(
            part_cache_dir, f"chunk_{index:04d}_letter", key, backend, "letter", prompt,
            RawLetter, max_tokens)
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
