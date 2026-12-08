from __future__ import annotations

import csv
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from . import SCHEMA_VERSION
from .detectors import deterministic_spans
from .errors import ReleaseError
from .models import CVExtraction, DocumentType
from .registry import EntityRegistry
from .util import (
    atomic_json, atomic_write, ensure_private_tree, normalized_key, sha256_file, stable_id,
    read_json, write_csv, write_jsonl,
)


def five_year_bucket(value: Any) -> str | None:
    if value in {None, ""}:
        return None
    text = str(value).strip()
    if text.casefold() in {"present", "current", "ongoing"}:
        return "present"
    match = re.search(r"\b(?:19|20)\d{2}\b", text)
    if not match:
        return None
    year = int(match.group())
    start = year - year % 5
    return f"{start}-{start + 4}"


def public_field(field: Any, transform: Any = None) -> dict[str, Any]:
    value = field.value
    if transform and value is not None:
        value = transform(value)
    flags = list(field.validation_flags)
    status = field.status.value
    null_reason = field.null_reason
    # Semantic fields are optional research values, never a channel for direct
    # identifiers. Preserve the protected extraction while suppressing an unsafe
    # researcher-facing value deterministically.
    if value is not None and deterministic_spans(str(value)):
        value = None
        status = "uncertain"
        null_reason = "ungrounded_value_rejected"
        flags = sorted(set(flags + ["deterministic_identifier_suppressed"]))
    return {"value": value, "status": status,
            "model_confidence": field.model_confidence,
            "confidence_source": field.confidence_source,
            "null_reason": null_reason,
            "validation_flags": flags}


CONTROLLED_VALUES = {
    "degree_type": {"associate", "bachelor", "bachelors", "ba", "b_a", "bs", "b_s",
                    "master", "masters", "ma", "m_a", "ms", "m_s", "mba", "mph", "jd",
                    "md", "phd", "ph_d", "doctorate", "postdoctoral", "other"},
    "job_category": {"academic_faculty", "academic_staff", "research", "teaching",
                     "administration", "industry", "government", "nonprofit", "student",
                     "postdoctoral", "other"},
    "position_type": {"faculty", "staff", "research", "teaching", "administrative",
                      "postdoctoral", "student", "industry", "government", "nonprofit",
                      "other"},
    "publication_type": {"journal_article", "conference_paper", "book", "book_chapter",
                         "working_paper", "preprint", "report", "thesis", "dissertation",
                         "review", "editorial", "other"},
}

CONTROLLED_ALIASES = {
    "job_category": {
        "faculty": "academic_faculty", "professor": "academic_faculty",
        "assistant_professor": "academic_faculty", "associate_professor": "academic_faculty",
        "academic": "academic_staff", "staff": "academic_staff",
        "postdoc": "postdoctoral", "postdoctoral_fellow": "postdoctoral",
    },
    "position_type": {
        "academic_faculty": "faculty", "professor": "faculty",
        "assistant_professor": "faculty", "associate_professor": "faculty",
        "administration": "administrative", "postdoc": "postdoctoral",
        "postdoctoral_fellow": "postdoctoral",
    },
    "publication_type": {
        "article": "journal_article", "journal": "journal_article",
        "conference": "conference_paper", "chapter": "book_chapter",
        "workingpaper": "working_paper", "working_papers": "working_paper",
    },
    "degree_type": {
        "bachelor_of_arts": "bachelor", "bachelor_of_science": "bachelor",
        "master_of_arts": "master", "master_of_science": "master",
        "doctor_of_philosophy": "phd", "dphil": "phd",
    },
}


def public_controlled_field(field: Any, kind: str) -> dict[str, Any]:
    """Suppress malformed optional categories without discarding protected evidence."""
    original_value = field.value
    result = public_field(field)
    value = original_value
    normalized = normalized_key(str(value)).replace(" ", "_") if value is not None else None
    normalized = CONTROLLED_ALIASES.get(kind, {}).get(normalized, normalized)
    invalid = bool(value is not None and (
        deterministic_spans(str(value)) or normalized not in CONTROLLED_VALUES[kind]))
    if invalid:
        result["value"] = None
        result["status"] = "uncertain"
        result["validation_flags"] = sorted(set(
            list(result["validation_flags"]) + ["invalid_controlled_value_suppressed"]))
        result["null_reason"] = "invalid_controlled_value"
    elif normalized is not None:
        result["value"] = normalized
    return result


def public_section(section: Any, items: list[dict[str, Any]]) -> dict[str, Any]:
    """Export section metadata without allowing model prose to carry an identifier."""
    reason = section.not_found_reason
    flags = list(section.validation_flags)
    if reason and deterministic_spans(str(reason)):
        reason = None
        flags = sorted(set(flags + ["unsafe_not_found_reason_suppressed"]))
    return {
        "status": section.status.value,
        "model_confidence": section.model_confidence,
        "confidence_source": "model" if section.model_confidence is not None else "none",
        "null_reason": ({"not_found": "source_absent", "model_failed": "model_failed",
                         "uncertain": "ungrounded_value_rejected"}
                        .get(section.status.value)),
        "not_found_reason": reason,
        "validation_flags": flags,
        "items": items,
    }


def _flat_field(prefix: str, value: dict[str, Any]) -> dict[str, Any]:
    return {
        f"{prefix}_value": value.get("value"),
        f"{prefix}_status": value.get("status"),
        f"{prefix}_model_confidence": value.get("model_confidence"),
        f"{prefix}_confidence_source": value.get("confidence_source"),
        f"{prefix}_null_reason": value.get("null_reason"),
        f"{prefix}_validation_flags": value.get("validation_flags", []),
    }


def _link_fields(prefix: str, entity_id: str | None, source_present: bool) -> dict[str, Any]:
    return {
        f"{prefix}_status": ("resolved" if entity_id else
                             "unresolved" if source_present else "not_found"),
        f"{prefix}_null_reason": (None if entity_id else
                                  "identity_unresolved" if source_present else "source_absent"),
    }


def public_cv(extraction: CVExtraction, registry: EntityRegistry,
              applicant_id: str, cv_version_index: int | None,
              is_primary_cv: bool) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    people_by_name = {
        normalized_key(mention.text): mention.resolved_entity_id
        for mention in extraction.mentions
        if mention.identifier_type == "person_name" and mention.resolved_entity_id
    }
    education: list[dict[str, Any]] = []
    for item in extraction.education.items:
        org_id = registry.find_alias(str(item.institution.value), ("organization_name",)) \
            if item.institution.value else None
        education.append({
            "education_id": item.item_id, "application_id": extraction.application_id,
            "document_id": extraction.document_id, "person_id": applicant_id,
            "organization_id": org_id, "cv_version_index": cv_version_index,
            "is_primary_cv": is_primary_cv,
            **_link_fields("organization_id", org_id, item.institution.value is not None),
            **_flat_field("degree_type", public_controlled_field(item.degree_type, "degree_type")),
            **_flat_field("academic_field", public_field(item.field)),
            **_flat_field("start_period", public_field(item.start_year, five_year_bucket)),
            **_flat_field("end_period", public_field(item.end_year, five_year_bucket)),
            **_flat_field("graduation_period", public_field(item.graduation_year, five_year_bucket)),
            "item_model_confidence": item.item_model_confidence,
        })
    employment: list[dict[str, Any]] = []
    for item in extraction.employment.items:
        org_id = registry.find_alias(str(item.organization.value), ("organization_name",)) \
            if item.organization.value else None
        employment.append({
            "employment_id": item.item_id, "application_id": extraction.application_id,
            "document_id": extraction.document_id, "person_id": applicant_id,
            "organization_id": org_id, "cv_version_index": cv_version_index,
            "is_primary_cv": is_primary_cv,
            **_link_fields("organization_id", org_id, item.organization.value is not None),
            **_flat_field("job_category", public_controlled_field(item.job_category, "job_category")),
            **_flat_field("position_type", public_controlled_field(item.position_type, "position_type")),
            **_flat_field("start_period", public_field(item.start_date, five_year_bucket)),
            **_flat_field("end_period", public_field(item.end_date, five_year_bucket)),
            "item_model_confidence": item.item_model_confidence,
        })
    publications: list[dict[str, Any]] = []
    authors: list[dict[str, Any]] = []
    for item in extraction.publications.items:
        strong = str(item.doi.value) if item.doi.value else (
            f"{item.title.value}|{item.year.value}" if item.title.value else item.item_id)
        work_id = registry.find_alias(strong, ("work_key",))
        venue_id = registry.find_alias(str(item.venue.value), ("venue_name", "organization_name")) \
            if item.venue.value else None
        publication_id = item.item_id
        publications.append({
            "publication_id": publication_id, "application_id": extraction.application_id,
            "document_id": extraction.document_id, "work_id": work_id,
            "venue_organization_id": venue_id, "cv_version_index": cv_version_index,
            "is_primary_cv": is_primary_cv,
            **_link_fields("work_id", work_id, item.title.value is not None),
            **_link_fields("venue_organization_id", venue_id, item.venue.value is not None),
            **_flat_field("publication_type", public_controlled_field(
                item.publication_type, "publication_type")),
            **_flat_field("publication_year", public_field(item.year)),
            "item_model_confidence": item.item_model_confidence,
        })
        for author in item.authors:
            person_id = applicant_id if author.is_applicant else (
                people_by_name.get(normalized_key(str(author.name.value)))
                if author.name.value else None)
            authors.append({
                "publication_id": publication_id, "work_id": work_id, "person_id": person_id,
                "author_position": author.author_position, "is_applicant": author.is_applicant,
                "model_confidence": author.name.model_confidence,
            })
    profile = {
        "schema_version": SCHEMA_VERSION, "application_id": extraction.application_id,
        "document_id": extraction.document_id, "person_id": applicant_id,
        "cv_version_index": cv_version_index, "is_primary_cv": is_primary_cv,
        "education": public_section(extraction.education, education),
        "employment": public_section(extraction.employment, employment),
        "publications": public_section(extraction.publications, publications),
        "research_fields": [public_field(row) for row in extraction.research_fields],
        "research_methods": [public_field(row) for row in extraction.research_methods],
        "extraction_flags": extraction.extraction_flags,
        "candidate_coverage": {
            name: coverage.model_dump(mode="json")
            for name, coverage in extraction.candidate_coverage.items()
        },
    }
    profile = _sanitize_structured_research_value(profile)
    normalized = {
        "education": _sanitize_structured_research_value(education),
        "employment": _sanitize_structured_research_value(employment),
        "publications": _sanitize_structured_research_value(publications),
        "publication_authors": _sanitize_structured_research_value(authors),
    }
    return profile, normalized


def _atomic_directory(target: Path, build: Any) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        build(temporary)
        if target.exists():
            shutil.rmtree(target)
        os.replace(temporary, target)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


OPAQUE_ID_PATTERN = re.compile(
    r"\b[a-z][a-z0-9]*_(?:[0-9a-f]{8}-[0-9a-f-]{8,}|[0-9a-f]{8,})\b",
    flags=re.IGNORECASE,
)
PLACEHOLDER_PATTERN = re.compile(r"\[\[[^\]]+\]\]")
ID_FIELDS = {
    "application_id", "document_id", "entity_id", "person_id", "organization_id",
    "venue_organization_id", "work_id", "education_id", "employment_id", "publication_id",
    "relationship_id",
    "source_id", "target_id", "recommender_person_id", "applicant_person_id",
    "primary_cv_document_id", "duplicate_of_document_id",
}
ID_LIST_FIELDS = {
    "document_ids", "excluded_document_ids",
}


def _sanitize_structured_research_value(value: Any, key: str | None = None) -> Any:
    """Remove direct identifiers from structured research values as a final export boundary.

    Join IDs are format-validated separately. Protected source/extraction artifacts remain
    unchanged; only the researcher-facing optional leaf is suppressed.
    """
    if isinstance(value, dict):
        return {child_key: _sanitize_structured_research_value(child, str(child_key))
                for child_key, child in value.items()}
    if isinstance(value, list):
        rows = [_sanitize_structured_research_value(child, key) for child in value]
        return [child for child in rows if child is not None]
    if isinstance(value, str) and value and key not in ID_FIELDS:
        masked = PLACEHOLDER_PATTERN.sub(" ", value)
        if deterministic_spans(masked):
            return None
    return value


def _alias_present(text: str, alias: str) -> bool:
    """Match a protected value as complete tokens, never as a substring.

    The document privacy gate uses the same boundary semantics.  Raw substring
    matching caused common fragments (for example a short surname contained in
    a longer word) to reject otherwise clean researcher packages.
    """
    tokens = alias.split()
    if not tokens:
        return False
    body = r"\s+".join(re.escape(token) for token in tokens)
    left = r"(?<!\w)" if tokens[0][0].isalnum() else ""
    right = r"(?!\w)" if tokens[-1][-1].isalnum() else ""
    return re.search(left + body + right, text, flags=re.IGNORECASE) is not None


def _protected_values(redactions: list[Any]) -> list[str]:
    """Accept legacy string inputs while preferring complete redaction records."""
    values: list[str] = []
    for row in redactions:
        value = row.get("text", "") if isinstance(row, dict) else row
        value = str(value).strip()
        if len(value) >= 3 and not value.isdigit():
            values.append(value)
    return sorted(set(values), key=len, reverse=True)


def _letter_rows(path: Path) -> list[dict[str, Any]]:
    """Parse researcher-visible letter rows, excluding JSON syntax from privacy matching."""
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="strict", newline="") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                return [{"document_id": None, "text": line}]
            rows.append(payload if isinstance(payload, dict) else {
                "document_id": None, "text": str(payload)})
    return rows


def _letter_alias_leak(path: Path, protected_redactions: list[Any]) -> bool:
    """Compare each letter only with aliases protected in that same document.

    Privacy validation is document-local.  Flattening aliases across a package
    made an over-redacted generic token from one document block unrelated
    letters, even though each letter independently passed its privacy gate.
    """
    global_values = _protected_values(
        [row for row in protected_redactions if not isinstance(row, dict)])
    by_document: dict[str, list[Any]] = {}
    for row in protected_redactions:
        if not isinstance(row, dict):
            continue
        document_id = str(row.get("document_id") or "")
        if document_id:
            by_document.setdefault(document_id, []).append(row)

    for row in _letter_rows(path):
        document_id = str(row.get("document_id") or "")
        aliases = global_values + _protected_values(by_document.get(document_id, []))
        narrative = PLACEHOLDER_PATTERN.sub(" ", str(row.get("text", "")))
        narrative = OPAQUE_ID_PATTERN.sub(" ", narrative)
        if any(_alias_present(narrative, alias) for alias in aliases):
            return True
    return False


def _package_leak_report(root: Path, protected_redactions: list[Any]) -> dict[str, list[str]]:
    """Scan researcher-visible values without interpreting serialization syntax as data."""
    report: dict[str, list[str]] = {}
    for path in root.rglob("*"):
        if not path.is_file() or path.name == "manifest.json":
            continue
        findings: list[str] = []
        rows: list[Any] = []
        if path.suffix == ".jsonl":
            # Iterate physical LF-delimited records. str.splitlines() also splits on
            # Unicode U+0085/U+2028/U+2029 characters that may legitimately occur
            # inside a JSON string and therefore corrupts otherwise valid JSONL.
            with path.open(encoding="utf-8", errors="strict", newline="") as handle:
                for line in handle:
                    if line.strip():
                        try:
                            rows.append(json.loads(line))
                        except json.JSONDecodeError:
                            findings.append("invalid_research_jsonl")
        elif path.suffix == ".json":
            try:
                rows.append(json.loads(path.read_text(encoding="utf-8", errors="ignore")))
            except json.JSONDecodeError:
                findings.append("invalid_research_json")
        elif path.suffix == ".csv":
            with path.open(encoding="utf-8", errors="ignore", newline="") as handle:
                rows.extend(csv.DictReader(handle))

        def scan(value: Any, key: str | None = None) -> None:
            if isinstance(value, dict):
                for child_key, child in value.items():
                    # Some schema-owned ID collections are grouped by status
                    # before their list values. Preserve the collection's ID
                    # semantics through that intermediate mapping rather than
                    # treating status labels as field names.
                    next_key = key if key in ID_LIST_FIELDS else str(child_key)
                    scan(child, next_key)
            elif isinstance(value, list):
                for child in value:
                    scan(child, key)
            elif isinstance(value, str) and value:
                if key in ID_FIELDS or key in ID_LIST_FIELDS:
                    if not OPAQUE_ID_PATTERN.fullmatch(value):
                        findings.append("invalid_opaque_join_id")
                    return
                # CSV represents nested structured fields as JSON strings. Parse
                # those values before scanning so decimal confidence values are
                # treated as numbers rather than phone-like digit sequences.
                stripped = value.strip()
                if stripped.startswith(("{", "[")):
                    try:
                        nested = json.loads(stripped)
                    except json.JSONDecodeError:
                        nested = None
                    if isinstance(nested, (dict, list)):
                        scan(nested, key)
                        return
                masked = PLACEHOLDER_PATTERN.sub(" ", value)
                if deterministic_spans(masked):
                    findings.append("deterministic_identifier_in_package")

        for row in rows:
            scan(row)

        # Alias comparison is meaningful for source-preserving narrative prose.
        # Applying it to serialized structured tables confuses permitted semantic
        # values and schema labels with identifiers that happened to be
        # over-redacted elsewhere in a document.
        if path.name == "recommendation_letters.jsonl":
            if _letter_alias_leak(path, protected_redactions):
                findings.append("protected_alias_in_letter_text")
        if findings:
            report[path.relative_to(root).as_posix()] = sorted(set(findings))
    return report


def _package_leaks(root: Path, protected_redactions: list[Any]) -> list[str]:
    return sorted({finding for findings in _package_leak_report(
        root, protected_redactions).values() for finding in findings})


def _counts(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    result: dict[str, int] = {}
    for row in rows:
        value = str(row.get(key) if row.get(key) is not None else "null")
        result[value] = result.get(value, 0) + 1
    return dict(sorted(result.items()))


def normalize_research_letter_text(value: str) -> str:
    """Normalize transport characters without rewriting source prose.

    JSON can represent Unicode line separators, but several JSONL consumers
    interpret them as physical record boundaries. A prior replacement pass can
    This transformation is limited to transport safety. Placeholder syntax is
    parsed separately and malformed delimiters are never silently repaired.
    """
    text = value.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u2028", "\n").replace("\u2029", "\n").replace("\u0085", "\n")
    return text


_PLACEHOLDER = re.compile(r"\[\[[A-Z][A-Z_]*(?::[A-Za-z0-9_-]+)?\]\]")


def valid_placeholder_syntax(text: str) -> bool:
    """Parse every placeholder delimiter; ordinary single brackets are prose."""
    if "[[[" in text or "]]]" in text:
        return False
    consumed = [False] * len(text)
    for match in _PLACEHOLDER.finditer(text):
        for index in range(match.start(), match.end()):
            consumed[index] = True
    for token in ("[[", "]]" ):
        start = 0
        while True:
            position = text.find(token, start)
            if position < 0:
                break
            if not all(consumed[position:position + len(token)]):
                return False
            start = position + len(token)
    return True


def application_id_crosswalk(
        applications: list[dict[str, Any]], metadata_csv: Path) -> list[dict[str, str]]:
    """Join opaque application IDs to the de-identified source Application ID.

    The source directory name is protected inventory metadata and is used only
    to derive the five-digit join value. Paths and filenames are never exported.
    """
    with metadata_csv.open(encoding="utf-8-sig", newline="") as handle:
        metadata_rows = list(csv.DictReader(handle))
    external_ids = {
        str(row.get("Application ID") or "").strip()
        for row in metadata_rows
        if str(row.get("Application ID") or "").strip()
    }
    rows: list[dict[str, str]] = []
    seen_external: set[str] = set()
    for application in applications:
        source_key = Path(str(application.get("source_application_path") or "")).name
        match = re.search(r"(?i)(?:^|[_-])(\d{5})$", source_key)
        external_id = match.group(1) if match else ""
        if external_id and external_id in external_ids and external_id not in seen_external:
            status = "matched"
            seen_external.add(external_id)
        elif external_id in seen_external:
            status = "duplicate_external_application_id"
        else:
            status = "unmatched"
            external_id = ""
        rows.append({
            "application_id": str(application["application_id"]),
            "application_data_id": external_id,
            "mapping_status": status,
        })
    return sorted(rows, key=lambda row: row["application_id"])


def build_candidate(output_root: Path, applications: list[dict[str, Any]],
                    processed: list[dict[str, Any]], registry: EntityRegistry,
                    application_metadata_csv: Path | None = None) -> Path:
    target = output_root / "researcher_candidate"
    released_ids: set[str] = set()
    protected_redactions = [redaction for row in processed
                            for redaction in row.get("redactions", [])]

    def build(root: Path) -> None:
        documents: list[dict[str, Any]] = []
        quality: list[dict[str, Any]] = []
        profiles: list[dict[str, Any]] = []
        letters: list[dict[str, Any]] = []
        tables = {key: [] for key in ("education", "employment", "publications",
                                      "publication_authors")}
        for row in processed:
            document = row["document"]
            privacy = row["privacy"]
            released = privacy.release_status == "validated_candidate"
            final_status = privacy.release_status
            final_failure_code = row.get("failure_code")
            normalized_letter_text = None
            if released and document.document_type == DocumentType.LETTER:
                normalized_letter_text = normalize_research_letter_text(
                    row["deidentified_text"])
                if not valid_placeholder_syntax(normalized_letter_text):
                    released = False
                    final_status = "withheld"
                    final_failure_code = "malformed_placeholder_syntax"
            documents.append({
                "schema_version": SCHEMA_VERSION, "application_id": document.application_id,
                "document_id": document.document_id, "document_type": document.document_type.value,
                "letter_index": document.letter_index,
                "classification_confidence": document.classification_confidence,
                "classification_source": document.classification_source,
                "classification_status": document.classification_status,
                "classification_reason_code": document.classification_reason_code,
                "duplicate_of_document_id": document.duplicate_of_document_id,
                "cv_version_index": document.cv_version_index,
                "is_primary_cv": document.is_primary_cv,
                "page_count": row.get("page_count", 0),
                "ocr_page_count": row.get("ocr_page_count", 0),
                "processing_status": row.get("processing_status", "completed"),
                "canonical_status": ("completed" if row.get("page_count", 0) else
                                     "not_available"),
                "semantic_status": row.get("extraction_status", "not_started"),
                "privacy_status": final_status,
                "release_status": final_status,
                "failure_code": final_failure_code,
                "exclusion_reason": (final_failure_code if not released else None),
            })
            quality.append({
                "application_id": document.application_id, "document_id": document.document_id,
                "document_type": document.document_type.value,
                "processing_status": row.get("processing_status", "completed"),
                "extraction_status": row.get("extraction_status", "completed"),
                "privacy_status": final_status,
                "release_status": final_status,
                "repair_count": privacy.repair_attempts,
                "failure_code": final_failure_code,
                "validation_flags": privacy.reason_codes,
            })
            if not released:
                continue
            if document.document_type == DocumentType.CV:
                profile, normalized = public_cv(
                    row["extraction"], registry, row["resolved"]["applicant_id"],
                    document.cv_version_index, document.is_primary_cv)
                profiles.append(profile)
                for key in tables:
                    tables[key].extend(normalized[key])
            else:
                letters.append({
                    "schema_version": SCHEMA_VERSION, "application_id": document.application_id,
                    "document_id": document.document_id, "letter_index": document.letter_index,
                    "recommender_person_id": registry.local_entity(
                        f"{document.document_id}:recommender", "person", "recommender",
                        document.application_id, document.document_id),
                    "applicant_person_id": row["resolved"]["applicant_id"],
                    "status": "released",
                    "text": normalized_letter_text,
                    "extraction_status": row["extraction"].extraction_status.value,
                    "extraction_null_reason": (
                        "model_failed" if row["extraction"].extraction_status.value ==
                        "model_failed" else None),
                    "extraction_model_confidence": row["extraction"].model_confidence,
                    "extraction_confidence_source": (
                        "model" if row["extraction"].model_confidence is not None else "none"),
                    "privacy_model_confidence": privacy.model_qa_confidence,
                    "privacy_confidence_source": (
                        "model" if privacy.model_qa_confidence is not None else "deterministic"),
                })
        released_ids.update(
            row["document_id"] for row in documents
            if row["release_status"] == "validated_candidate")
        public_apps = [{
            "application_id": row["application_id"], "status": row["status"],
            "inventory_flags": row["inventory_flags"],
            "document_count": len(row["document_ids"]),
            "discovered_cv_count": row.get("discovered_cv_count", 0),
            "distinct_cv_count": row.get("distinct_cv_count", 0),
            "recommendation_letter_count": row.get("recommendation_letter_count", 0),
            "other_document_count": row.get("other_document_count", 0),
            "primary_cv_document_id": row.get("primary_cv_document_id"),
            "inventory_status": row.get("status"),
        } for row in applications]
        write_csv(root / "applications.csv",
                  ["application_id", "status", "inventory_flags", "document_count",
                   "discovered_cv_count", "distinct_cv_count", "recommendation_letter_count",
                   "other_document_count", "primary_cv_document_id", "inventory_status"],
                  public_apps)
        if application_metadata_csv is not None:
            crosswalk = application_id_crosswalk(applications, application_metadata_csv)
            write_csv(root / "application_id_crosswalk.csv",
                      ["application_id", "application_data_id", "mapping_status"],
                      crosswalk)
        write_jsonl(root / "documents.jsonl", documents)
        write_jsonl(root / "cv_profiles.jsonl", profiles)
        write_jsonl(root / "recommendation_letters.jsonl", letters)
        def field_names(prefix: str) -> list[str]:
            return [f"{prefix}_{suffix}" for suffix in (
                "value", "status", "model_confidence", "confidence_source", "null_reason",
                "validation_flags")]
        specifications = {
            "education": ["education_id", "application_id", "document_id", "person_id",
                          "organization_id", "organization_id_status",
                          "organization_id_null_reason", "cv_version_index", "is_primary_cv",
                          *field_names("degree_type"), *field_names("academic_field"),
                          *field_names("start_period"), *field_names("end_period"),
                          *field_names("graduation_period"), "item_model_confidence"],
            "employment": ["employment_id", "application_id", "document_id", "person_id",
                           "organization_id", "organization_id_status",
                           "organization_id_null_reason", "cv_version_index", "is_primary_cv",
                           *field_names("job_category"), *field_names("position_type"),
                           *field_names("start_period"), *field_names("end_period"),
                           "item_model_confidence"],
            "publications": ["publication_id", "application_id", "document_id", "work_id",
                             "work_id_status", "work_id_null_reason", "venue_organization_id",
                             "venue_organization_id_status", "venue_organization_id_null_reason",
                             "cv_version_index", "is_primary_cv",
                             *field_names("publication_type"),
                             *field_names("publication_year"), "item_model_confidence"],
            "publication_authors": ["publication_id", "work_id", "person_id", "author_position",
                                    "is_applicant", "model_confidence"],
        }
        for name, fields in specifications.items():
            write_csv(root / f"{name}.csv", fields, tables[name])
        relationship_candidates = registry.public_relationships(released_ids)
        referenced_ids = {
            str(value) for table in tables.values() for row in table
            for key, value in row.items()
            if key in {"person_id", "organization_id", "venue_organization_id", "work_id"}
            and value
        }
        referenced_ids.update(str(row["person_id"]) for row in profiles if row.get("person_id"))
        referenced_ids.update(str(row["recommender_person_id"]) for row in letters
                              if row.get("recommender_person_id"))
        referenced_ids.update(str(row["applicant_person_id"]) for row in letters
                              if row.get("applicant_person_id"))
        referenced_ids.update(str(row[key]) for row in relationship_candidates
                              for key in ("source_id", "target_id"))
        entities = [row for row in registry.public_entities()
                    if str(row["entity_id"]) in referenced_ids]
        write_csv(root / "entities.csv",
                  ["entity_id", "entity_type", "document_count", "application_count",
                   "identity_linkage_confidence", "resolution_method"], entities)
        entity_fields = ["entity_id", "entity_type", "document_count", "application_count",
                         "identity_linkage_confidence", "resolution_method"]
        write_csv(root / "people.csv", entity_fields,
                  [row for row in entities if row["entity_type"] == "person"])
        write_csv(root / "organizations.csv", entity_fields,
                  [row for row in entities if row["entity_type"] == "org"])
        write_csv(root / "works.csv", entity_fields,
                  [row for row in entities if row["entity_type"] == "work"])
        exported_entity_ids = {str(row["entity_id"]) for row in entities}
        relationships = [
            row for row in relationship_candidates
            if str(row["source_id"]) in exported_entity_ids
            and str(row["target_id"]) in exported_entity_ids
        ]
        excluded_relationship_count = len(relationship_candidates) - len(relationships)
        write_csv(root / "relationships.csv",
                  ["relationship_id", "relationship_type", "source_id", "target_id",
                   "application_id", "document_id", "confidence", "validation_status"], relationships)
        write_csv(root / "quality.csv",
                  ["application_id", "document_id", "document_type", "processing_status",
                   "extraction_status", "privacy_status", "release_status", "repair_count",
                   "failure_code", "validation_flags"], quality)
        dictionary = {
            "schema_version": SCHEMA_VERSION,
            "join_keys": ["application_id", "document_id", "entity_id", "work_id",
                          "organization_id", "person_id"],
            "canonical_files": ["documents.jsonl", "cv_profiles.jsonl",
                                "recommendation_letters.jsonl"],
            "field_contract": {
                "status": ["found", "not_found", "not_applicable", "uncertain",
                           "model_failed"],
                "null_reason": ["source_absent", "not_applicable", "unreadable_source",
                                "model_failed", "ungrounded_value_rejected",
                                "invalid_controlled_value", "identity_unresolved"],
                "confidence_source": ["model", "deterministic", "derived", "none"],
            },
            "notes": [
                "All IDs are opaque controlled join keys.",
                "Model confidence is preserved exactly; deterministic and derived values identify their source.",
                "Every null semantic value has a status and null reason.",
                "All distinct CV versions are retained; is_primary_cv selects one quality-ranked version per application.",
                "When configured, application_id_crosswalk.csv maps the opaque application_id to the de-identified Application ID supplied in application metadata.",
                "Recognizable journal and periodical venue names are retained in recommendation narrative; people, institutions, contacts, and publication titles remain de-identified.",
                "Duplicate and other documents remain in coverage metadata without semantic content.",
                "Withheld documents contain no research content.",
            ],
        }
        atomic_json(root / "data_dictionary.json", dictionary, 0o644)
        release_ledger = {
            "schema_version": SCHEMA_VERSION,
            "document_ids": {
                status: sorted(row["document_id"] for row in documents
                               if row["release_status"] == status)
                for status in ("validated_candidate", "review_required", "withheld")
            },
            "excluded_document_ids": sorted(
                row["document_id"] for row in documents
                if row["processing_status"] == "excluded"),
        }
        atomic_json(root / "release_ledger.json", release_ledger, 0o644)
        summary = {
            "schema_version": SCHEMA_VERSION,
            "document_count": len(documents),
            "released_document_count": len(released_ids),
            "review_required_document_count": sum(
                row["release_status"] == "review_required" for row in documents),
            "withheld_document_count": sum(
                row["release_status"] == "withheld"
                and row["processing_status"] != "excluded" for row in documents),
            "excluded_document_count": sum(
                row["processing_status"] == "excluded" for row in documents),
            "relationship_count": len(relationships),
            "excluded_dangling_relationship_count": excluded_relationship_count,
            "classification_counts": _counts(documents, "document_type"),
            "release_status_counts": _counts(documents, "release_status"),
            "processing_status_counts": _counts(documents, "processing_status"),
            "cv_section_status_counts": {
                name: _counts([profile[name] for profile in profiles], "status")
                for name in ("education", "employment", "publications")
            },
            "cv_candidate_coverage": {
                name: {
                    key: sum(int(profile.get("candidate_coverage", {}).get(name, {}).get(key, 0))
                             for profile in profiles)
                    for key in ("candidate_count", "attempted_count",
                                "accepted_candidate_count", "emitted_item_count",
                                "candidate_linked_item_count", "accepted_item_count",
                                "grounded_item_count", "non_item_count", "unresolved_count",
                                "failed_count")
                }
                for name in ("education", "employment", "publications")
            },
            "null_reason_counts": _counts([
                {"reason": value}
                for table in tables.values() for row in table
                for key, value in row.items() if key.endswith("_null_reason") and value
            ], "reason"),
            "identity_resolution_method_counts": _counts(entities, "resolution_method"),
            "protected_identity_advisory_count": registry.identity_advisory_count(),
        }
        atomic_json(root / "quality_summary.json", summary, 0o644)
        atomic_write(root / "README.md", RESEARCHER_README, 0o644)
        report = _package_leak_report(root, protected_redactions)
        leaks = sorted({finding for findings in report.values() for finding in findings})
        validation_report = (output_root / "protected" / "qa_reports" /
                             "package_export_validation.json")
        if leaks:
            atomic_json(validation_report, {
                            "schema_version": SCHEMA_VERSION,
                            "status": "failed",
                            "findings_by_file": report,
                        }, 0o600)
            raise ReleaseError("candidate_package_privacy_validation_failed")
        validation_report.unlink(missing_ok=True)
        files = {path.relative_to(root).as_posix(): sha256_file(path)
                 for path in root.rglob("*") if path.is_file()}
        atomic_json(root / "manifest.json", {
            "schema_version": SCHEMA_VERSION, "release_status": "candidate",
            "classification": "controlled-deidentified-research-data", "files": files,
            "counts": summary,
        }, 0o644)

    _atomic_directory(target, build)
    final_summary = read_json(target / "quality_summary.json")
    final_ledger = read_json(target / "release_ledger.json")
    metrics_root = output_root / "metrics"
    metrics_root.mkdir(parents=True, exist_ok=True)
    atomic_json(metrics_root / "final_export_summary.json", {
        **final_summary,
        "document_ids": final_ledger["document_ids"],
        "excluded_document_ids": final_ledger["excluded_document_ids"],
    }, 0o600)
    run_summary_path = metrics_root / "run_summary.json"
    if run_summary_path.exists():
        run_summary = read_json(run_summary_path)
        for key in ("document_count", "released_document_count",
                    "review_required_document_count", "withheld_document_count",
                    "excluded_document_count"):
            run_summary[key] = final_summary[key]
        run_summary["finalized_from_export_ledger"] = True
        atomic_json(run_summary_path, run_summary, 0o600)
    return target


RESEARCHER_README = """# Academic application research dataset — Pipeline V2.2

This candidate package contains de-identified structured CV data and source-preserving
recommendation-letter text. Direct identifiers, organization names, work titles, source paths,
filenames, evidence geometry, and protected mappings are excluded. Stable opaque IDs are join
keys and remain controlled linkable data. Recognizable journal and periodical venue names are
retained as research content; people, institutions, contacts, and publication titles are not.

Start with `quality_summary.json`, `documents.jsonl`, and `data_dictionary.json`. `applications.csv`
reports arbitrary discovered CV/letter counts and the selected primary CV. Use
`application_id_crosswalk.csv`, when present, to join the opaque `application_id` to the
de-identified `Application ID` supplied with application metadata. Use
`cv_profiles.jsonl` for complete nested CV records, normalized education/employment/publication
CSV tables for analysis, and `recommendation_letters.jsonl` for de-identified narrative text.
All distinct CV versions are retained; filter `is_primary_cv=true` for one CV per application.
Every semantic CSV value has adjacent status, confidence, confidence-source, and null-reason
columns, so a missing source value is distinguishable from a model or validation failure.
`people.csv`, `organizations.csv`, `works.csv`, and `relationships.csv` support graph analysis.
Failed, duplicate, other, and withheld documents appear only in coverage and quality metadata.
"""


def select_review_sample(processed: list[dict[str, Any]], fraction: float,
                         minimum: int) -> list[dict[str, Any]]:
    eligible = [row for row in processed
                if row["privacy"].release_status == "validated_candidate"]
    count = min(len(eligible), max(minimum, int(len(eligible) * fraction + 0.999)))
    ranked = sorted(eligible, key=lambda row: (
        -int(row.get("ocr_page_count", 0) > 0),
        -row["privacy"].repair_attempts,
        -row.get("page_count", 0),
        row["document"].document_id,
    ))
    if count >= len(ranked):
        chosen = ranked
    else:
        head = ranked[:max(1, count // 2)]
        remainder = ranked[len(head):]
        step = len(remainder) / max(1, count - len(head))
        chosen = head + [remainder[min(int(index * step), len(remainder) - 1)]
                         for index in range(count - len(head))]
    return [{"document_id": row["document"].document_id,
             "application_id": row["document"].application_id,
             "document_type": row["document"].document_type.value,
             "review_decision": "", "reviewer_note": ""} for row in chosen]


def validate_review(decisions: Path, expected_ids: set[str]) -> dict[str, Any]:
    with decisions.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    ids = {row.get("document_id", "") for row in rows}
    if ids != expected_ids or any(row.get("review_decision", "").strip().casefold() != "pass"
                                  for row in rows):
        raise ReleaseError("review_sample_incomplete_or_failed")
    return {"reviewed_document_count": len(rows), "document_ids": sorted(ids)}


def release_candidate(output_root: Path, approval: dict[str, Any]) -> Path:
    candidate = output_root / "researcher_candidate"
    target = output_root / "researcher"
    if not candidate.is_dir():
        raise ReleaseError("candidate_package_missing")

    def build(root: Path) -> None:
        for source in candidate.rglob("*"):
            relative = source.relative_to(candidate)
            destination = root / relative
            if source.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        manifest["release_status"] = "ready"
        manifest["review"] = approval
        manifest["files"] = {path.relative_to(root).as_posix(): sha256_file(path)
                             for path in root.rglob("*")
                             if path.is_file() and path.name != "manifest.json"}
        atomic_json(root / "manifest.json", manifest, 0o644)

    _atomic_directory(target, build)
    return target


def validate_candidate_package(output_root: Path) -> dict[str, Any]:
    candidate = output_root / "researcher_candidate"
    if not candidate.is_dir() or not (candidate / "manifest.json").exists():
        raise ReleaseError("candidate_package_missing")
    redactions = _current_protected_redactions(output_root)
    leaks = _package_leaks(candidate, redactions)
    if leaks:
        raise ReleaseError("candidate_package_privacy_validation_failed")
    manifest = json.loads((candidate / "manifest.json").read_text(encoding="utf-8"))
    for relative, expected in manifest.get("files", {}).items():
        path = candidate / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise ReleaseError("candidate_manifest_checksum_failed")
    entities: set[str] = set()
    with (candidate / "entities.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            entities.add(row["entity_id"])
    with (candidate / "relationships.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["source_id"] not in entities or row["target_id"] not in entities:
                raise ReleaseError("relationship_foreign_key_failed")
    return {"status": "valid", "file_count": len(manifest.get("files", {})),
            "entity_count": len(entities)}


def _current_protected_redactions(output_root: Path) -> list[dict[str, Any]]:
    """Return the redactions belonging to the current privacy artifacts.

    ``protected/redactions.jsonl`` is an append-only audit ledger and can contain
    superseded detections from earlier repair attempts.  Candidate export is
    built from the current per-document privacy artifacts, so independent
    validation must use the same snapshot.  The ledger remains a compatibility
    fallback for older runs without checkpoint privacy artifacts.
    """
    redactions: list[dict[str, Any]] = []
    privacy_paths = sorted(
        (output_root / "protected" / "checkpoints").glob("*/privacy.json")
    )
    if privacy_paths:
        for path in privacy_paths:
            payload = json.loads(path.read_text(encoding="utf-8", errors="strict"))
            rows = payload.get("redactions", []) if isinstance(payload, dict) else []
            if not isinstance(rows, list):
                raise ReleaseError("invalid_current_privacy_artifact")
            redactions.extend(row for row in rows if isinstance(row, dict))
        return redactions

    protected_redactions = output_root / "protected" / "redactions.jsonl"
    if protected_redactions.exists():
        # Read physical JSONL records. Unicode line-separator characters may
        # legitimately occur inside protected text values.
        with protected_redactions.open(encoding="utf-8", errors="strict",
                                        newline="") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    if isinstance(row, dict):
                        redactions.append(row)
    return redactions
