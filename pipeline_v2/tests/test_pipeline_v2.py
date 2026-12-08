from __future__ import annotations

import csv
import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pymupdf
import pytest
import httpx
from pydantic import ValidationError

from academic_pipeline_v2.audit import build_privacy_audit
from academic_pipeline_v2.config import ModelConfig, NERConfig, PipelineConfig
from academic_pipeline_v2.cv_candidates import batch_candidates, generate_cv_candidates
from academic_pipeline_v2.exporter import (
    _alias_present, _package_leaks, _sanitize_structured_research_value,
    application_id_crosswalk,
    normalize_research_letter_text, public_controlled_field, public_field,
    valid_placeholder_syntax, validate_candidate_package,
)
from academic_pipeline_v2.evaluation import evaluate_run
from academic_pipeline_v2.extraction import extract_canonical
from academic_pipeline_v2.inventory import build_inventory
from academic_pipeline_v2.models import DocumentRecord, DocumentType
from academic_pipeline_v2.models import (
    CanonicalDocument, CanonicalPage, EntityMention, EvidenceSpan, ExtractedField,
    ModelResponse, PrivacyFinding, PrivacyResult, ValueStatus,
)
from academic_pipeline_v2.ner import NERSpan
from academic_pipeline_v2.privacy import (
    RawCandidateReview, _scan, apply_replacements, retained_journal_name, validate_privacy,
)
from academic_pipeline_v2.pipeline import (
    _bounded_results, _load_canonicals, apply_ner_review_stage, export_candidate_stage,
    extract_stage, finalize_review_stage, inventory_stage, load_inventory, process_stage, release_stage,
)
from academic_pipeline_v2.checkpoints import CheckpointStore
from academic_pipeline_v2.registry import EntityRegistry
from academic_pipeline_v2.inference import VLLMBackend
from academic_pipeline_v2.semantic import (
    RawEducationSection, RawEmploymentSection, RawField, RawLetter, RawMention,
    RawPublicationSection, RawSections, RawCV, _field, _mentions, _merge_raw_cv,
    _merge_raw_letters,
    _validated_completion, extract_cv,
)


def test_research_letter_transport_normalization_is_narrow() -> None:
    text = "First\u2028[[[PERSON:person_123]]]\u2029ordinary [brackets]"
    normalized = normalize_research_letter_text(text)
    assert normalized == "First\n[[[PERSON:person_123]]]\nordinary [brackets]"
    assert "\u2028" not in normalized
    assert not valid_placeholder_syntax(normalized)


def test_placeholder_parser_rejects_malformed_brackets() -> None:
    assert valid_placeholder_syntax("Hello [[PERSON:person_123]] and [[EMAIL]]")
    assert not valid_placeholder_syntax("Hello [[[PERSON:person_123]]]")
    assert not valid_placeholder_syntax("Hello [[PERSON:person_123]")
from academic_pipeline_v2.errors import InferenceError
from academic_pipeline_v2.inference import MockBackend
from academic_pipeline_v2.util import sha256_file


def make_pdf(path: Path, text: str) -> None:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_textbox(pymupdf.Rect(50, 50, 550, 790), text, fontsize=9)
    document.save(path)
    document.close()


def make_application(root: Path, name: str = "application_001") -> Path:
    application = root / name
    application.mkdir(parents=True)
    cv = "\n".join([
        "Applicant Alice | alice@example.edu | 555-111-2222",
        "EDUCATION",
        "EDUCATION|Example University|PhD|Economics|2017|2022",
        "EMPLOYMENT",
        "EMPLOYMENT|Example University|Assistant Professor|academic_faculty|2022|present",
        "PUBLICATIONS",
        "PUBLICATION|Important Paper|journal_article|2024|Example Journal|Applicant Alice;Coauthor Carl",
    ])
    make_pdf(application / "Applicant_CV.pdf", cv)
    for index in range(1, 4):
        make_pdf(application / f"recommendation_{index}.pdf",
                 "Recommender Rita recommends Applicant Alice for this position.\n"
                 "Contact rita@example.edu at Example University.")
    return application


def config_for(tmp_path: Path) -> PipelineConfig:
    inputs = tmp_path / "applications"
    make_application(inputs)
    policy = tmp_path / "privacy.yaml"
    policy.write_text("version: '2.0'\n", encoding="utf-8")
    return PipelineConfig.model_validate({
        "input_roots": [inputs], "output_root": tmp_path / "run",
        "state_root": tmp_path / "state", "namespace": "synthetic",
        "cpu_workers": 2, "ocr": {"enabled": False},
        "model": {"backend": "mock", "model": "mock", "max_inflight": 2},
        "ner": {"enabled": True, "backend": "mock"},
        "privacy": {"policy_path": policy, "maximum_repairs": 2,
                    "review_fraction": 0.10, "review_minimum": 2,
                    "require_human_review": True},
    })


def test_inventory_and_canonical_offsets(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    applications, documents = build_inventory(config)
    assert len(applications) == 1
    assert len(documents) == 4
    assert not applications[0].inventory_flags
    cv = next(row for row in documents if row.document_type == DocumentType.CV)
    canonical = extract_canonical(cv, config.ocr)
    assert "Applicant Alice" in canonical.text
    assert canonical.pages[0].blocks
    for block in canonical.pages[0].blocks:
        assert canonical.text[block.document_start:block.document_end] == block.text


def test_content_classification_supports_arbitrary_counts_versions_and_duplicates(
        tmp_path: Path) -> None:
    config = config_for(tmp_path)
    application = config.input_roots[0] / "irregular_application"
    application.mkdir()
    make_pdf(application / "Applicant_CV.pdf", "CURRICULUM VITAE\nEDUCATION\nPUBLICATIONS")
    make_pdf(application / "resume_latest.pdf", "EDUCATION\nEMPLOYMENT\nPUBLICATIONS")
    make_pdf(application / "support.pdf", "I strongly recommend Applicant Alice. Sincerely.")
    make_pdf(application / "reference.pdf", "Letter of reference. I recommend Applicant Alice.")
    shutil.copy2(application / "support.pdf", application / "copy.pdf")
    make_pdf(application / "transcript.pdf", "Course grades and academic record")

    inventory_stage(config)
    process_stage(config)
    applications, documents = load_inventory(config)
    current = next(row for row in applications
                   if row.source_application_path == "irregular_application")
    rows = [row for row in documents if row.application_id == current.application_id]
    assert current.distinct_cv_count == 2
    assert current.recommendation_letter_count == 2
    assert current.other_document_count == 1
    assert current.primary_cv_document_id
    assert sum(row.is_primary_cv for row in rows) == 1
    assert sum(bool(row.duplicate_of_document_id) for row in rows) == 1
    assert all(row.classification_status != "unclassified" for row in rows)


def test_canonical_corpus_is_loaded_lazily(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    _, documents = inventory_stage(config)
    extract_stage(config)
    artifacts = _load_canonicals(config, documents)
    assert not hasattr(artifacts, "values")
    assert set(artifacts.records) == {record.document_id for record in documents}
    first = artifacts.get(documents[0].document_id)
    assert first is not None
    assert first.document_id == documents[0].document_id


def test_new_run_reuses_only_compatible_letter_semantics(tmp_path: Path) -> None:
    original = config_for(tmp_path / "original")
    process_stage(original)
    revised = original.model_copy(update={
        "output_root": tmp_path / "revised_run",
        "state_root": tmp_path / "revised_state",
        "reuse_canonical_from": original.output_root,
        "reuse_semantic_from": original.output_root,
    })
    process_stage(revised)
    _, documents = load_inventory(revised)
    letters = [row for row in documents if row.document_type == DocumentType.LETTER]
    assert letters
    for letter in letters:
        checkpoint = json.loads((
            revised.output_root / "protected" / "checkpoints" / letter.document_id /
            "checkpoint.json").read_text(encoding="utf-8"))
        assert checkpoint["metrics"]["semantic"]["reused_from_compatible_run"] is True
        assert checkpoint["metrics"]["semantic"]["calls"] == 0


def test_bounded_scheduler_never_queues_the_full_corpus() -> None:
    records = [DocumentRecord(
        application_id="application_12345678901234567890",
        document_id=f"document_{index:020d}",
        document_type=DocumentType.CV,
        source_path=f"/protected/{index}.pdf",
        source_relative_path=f"application/{index}.pdf",
        source_sha256=f"{index:064x}",
    ) for index in range(40)]
    lock = threading.Lock()
    active = 0
    peak = 0

    def worker(record: DocumentRecord) -> str:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.002)
        with lock:
            active -= 1
        return record.document_id

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(_bounded_results(executor, records, worker, 4))
    assert len(results) == len(records)
    assert peak <= 4


def test_semantic_confidence_is_required_and_never_invented() -> None:
    assert "model_confidence" in RawField.model_json_schema()["required"]
    with pytest.raises(ValidationError):
        RawField(value="Economics", status="found", start=0, end=9)
    with pytest.raises(ValidationError):
        RawField(value="Economics", status="found", model_confidence=None,
                 start=0, end=9)
    failed = RawField(value=None, status="model_failed", model_confidence=None)
    assert failed.model_confidence is None
    with pytest.raises(ValidationError):
        RawField(value="Economics", status="complete", model_confidence=0.9)


def test_semantic_validation_repair_reports_safe_locations_and_retries() -> None:
    class Backend:
        def __init__(self):
            self.prompts = []

        def complete(self, task, prompt, schema, max_tokens):
            self.prompts.append(prompt)
            payloads = [
                {"status": "found", "mentions": [], "relationships": []},
                {"status": "found", "model_confidence": None,
                 "mentions": [], "relationships": []},
                {"status": "found", "model_confidence": 0.91,
                 "mentions": [], "relationships": []},
            ]
            return ModelResponse(payload=payloads[len(self.prompts) - 1],
                                 latency_seconds=0.01)

    backend = Backend()
    result, responses = _validated_completion(backend, "letter", "SOURCE", RawLetter, 100)
    assert result.model_confidence == 0.91
    assert len(responses) == 3
    assert "model_confidence" in backend.prompts[1]
    assert "SOURCE" in backend.prompts[2]


def test_letter_chunk_merge_preserves_model_failed_status() -> None:
    failed = RawLetter(status="model_failed", model_confidence=None,
                       mentions=[], relationships=[])
    merged = _merge_raw_letters([failed])
    assert merged.status == "model_failed"
    assert merged.model_confidence is None

    not_found = RawLetter(status="not_found", model_confidence=0.93,
                          mentions=[], relationships=[])
    merged = _merge_raw_letters([not_found])
    assert merged.status == "not_found"
    assert merged.model_confidence == 0.93


def test_package_leak_scan_uses_token_boundaries_and_masks_opaque_ids(tmp_path: Path) -> None:
    package = tmp_path / "candidate"
    package.mkdir()
    (package / "entities.csv").write_text(
        "entity_id,description\n"
        "person_12345678-1234-1234-1234-123456789abc,Anderson research\n"
        "organization_abcdef1234567890,Economics\n",
        encoding="utf-8",
    )
    assert _alias_present("Anderson research", "And") is False
    assert _alias_present("Alice Smith", "Alice Smith") is True
    assert _package_leaks(package, ["And"]) == []

    (package / "data.jsonl").write_text(
        '{"text":"Contact alice@example.edu"}\n', encoding="utf-8")
    assert "deterministic_identifier_in_package" in _package_leaks(package, [])


def test_release_ledger_plural_id_fields_are_schema_validated(tmp_path: Path) -> None:
    package = tmp_path / "candidate"
    package.mkdir()
    (package / "release_ledger.json").write_text(
        json.dumps({
            "schema_version": "2.2",
            "document_ids": {
                "validated_candidate": ["document_1234567890abcdef"],
                "review_required": [],
                "withheld": ["document_abcdef1234567890"],
            },
            "excluded_document_ids": ["document_fedcba0987654321"],
        }),
        encoding="utf-8",
    )
    assert _package_leaks(package, []) == []

    (package / "release_ledger.json").write_text(
        json.dumps({
            "schema_version": "2.2",
            "document_ids": {"validated_candidate": ["not-an-opaque-id"]},
            "excluded_document_ids": [],
        }),
        encoding="utf-8",
    )
    assert _package_leaks(package, []) == ["invalid_opaque_join_id"]


def test_application_id_crosswalk_maps_inventory_without_exporting_paths(tmp_path: Path) -> None:
    metadata = tmp_path / "applications.csv"
    metadata.write_text(
        "Application ID,JPF#\n62494,JPF01795\n62792,JPF01795\n",
        encoding="utf-8",
    )
    rows = application_id_crosswalk([
        {"application_id": "application_aaaaaaaaaaaaaaaa",
         "source_application_path": "application_62494"},
        {"application_id": "application_bbbbbbbbbbbbbbbb",
         "source_application_path": "nested/application_62792"},
    ], metadata)
    assert [row["application_data_id"] for row in rows] == ["62494", "62792"]
    assert all(row["mapping_status"] == "matched" for row in rows)
    assert all("source" not in key for row in rows for key in row)


def test_recommendation_letter_retains_journal_names() -> None:
    text = "The article appeared in the American Economic Review."
    start = text.index("American Economic Review")
    end = start + len("American Economic Review")
    document = CanonicalDocument(
        application_id="application_aaaaaaaaaaaaaaaa",
        document_id="document_aaaaaaaaaaaaaaaa",
        document_type=DocumentType.LETTER,
        source_sha256="0" * 64,
        source_reference="protected",
        text=text,
        pages=[CanonicalPage(
            page=1, text=text, document_start=0, document_end=len(text),
            extraction_method="native", extraction_status=ValueStatus.FOUND,
        )],
        extraction_status=ValueStatus.FOUND,
    )
    mention = EntityMention(
        mention_id="mention_aaaaaaaaaaaaaaaa",
        identifier_type="organization",
        person_role="unknown",
        text="American Economic Review",
        detector="model",
        evidence=EvidenceSpan(
            page=1, start=start, end=end, text_sha256="1" * 64,
            extraction_method="native",
        ),
        grounded=True,
        local_entity_id="local_aaaaaaaaaaaaaaaa",
        model_confidence=0.95,
    )
    output, redactions = apply_replacements(document, [mention])
    assert retained_journal_name(mention.text)
    assert output == text
    assert redactions == []


def test_jsonl_validator_preserves_unicode_line_separator_inside_text(tmp_path: Path) -> None:
    package = tmp_path / "candidate"
    package.mkdir()
    write_jsonl = package / "recommendation_letters.jsonl"
    write_jsonl.write_text(
        json.dumps({"document_id": "document_aaaaaaaa", "text": "First\u2028Second"},
                   ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    assert _package_leaks(package, []) == []


def test_public_semantic_field_suppresses_direct_identifier() -> None:
    unsafe = ExtractedField(value="author@example.edu", status=ValueStatus.FOUND,
                            model_confidence=0.92)
    exported = public_field(unsafe)
    assert exported["value"] is None
    assert exported["status"] == "uncertain"
    assert "deterministic_identifier_suppressed" in exported["validation_flags"]


def test_csv_nested_confidence_is_not_misclassified_as_phone(tmp_path: Path) -> None:
    package = tmp_path / "candidate"
    package.mkdir()
    nested = json.dumps({"value": "journal_article", "status": "found",
                         "model_confidence": 0.1234567890123456,
                         "validation_flags": []})
    with (package / "publications.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, ["publication_type"])
        writer.writeheader()
        writer.writerow({"publication_type": nested})
    assert _package_leaks(package, []) == []


def test_structured_export_boundary_suppresses_nested_identifier() -> None:
    payload = {
        "publication_id": "publication_abcdef1234567890",
        "publication_year": {"value": "doi:10.1234/unsafe", "status": "found"},
        "validation_flags": ["safe_flag", "contact@example.edu"],
    }
    sanitized = _sanitize_structured_research_value(payload)
    assert sanitized["publication_id"] == payload["publication_id"]
    assert sanitized["publication_year"]["value"] is None
    assert sanitized["validation_flags"] == ["safe_flag"]


def test_package_leak_scan_rejects_complete_protected_alias(tmp_path: Path) -> None:
    package = tmp_path / "candidate"
    package.mkdir()
    (package / "recommendation_letters.jsonl").write_text(
        '{"text":"Professor Alice Smith recommends the applicant."}\n', encoding="utf-8")
    assert _package_leaks(package, ["Alice Smith"]) == ["protected_alias_in_letter_text"]


def test_package_alias_scan_is_document_local(tmp_path: Path) -> None:
    package = tmp_path / "candidate"
    package.mkdir()
    letters = package / "recommendation_letters.jsonl"
    letters.write_text(
        '{"document_id":"document_aaaaaaaa","text":"Economics is relevant."}\n',
        encoding="utf-8",
    )
    other_document = [{"document_id": "document_bbbbbbbb", "text": "Economics"}]
    assert _package_leaks(package, other_document) == []

    same_document = [{"document_id": "document_aaaaaaaa", "text": "Economics"}]
    assert _package_leaks(package, same_document) == ["protected_alias_in_letter_text"]


def test_independent_candidate_validation_preserves_redaction_document_scope(
        tmp_path: Path) -> None:
    candidate = tmp_path / "researcher_candidate"
    protected = tmp_path / "protected"
    candidate.mkdir(); protected.mkdir()
    (candidate / "recommendation_letters.jsonl").write_text(
        '{"document_id":"document_aaaaaaaa","text":"Economics is relevant."}\n',
        encoding="utf-8",
    )
    (candidate / "entities.csv").write_text(
        "entity_id,entity_type,document_count,application_count\n",
        encoding="utf-8",
    )
    (candidate / "relationships.csv").write_text(
        "relationship_id,relationship_type,source_id,target_id,application_id,"
        "document_id,confidence,validation_status\n",
        encoding="utf-8",
    )
    files = {path.name: sha256_file(path) for path in candidate.iterdir()}
    (candidate / "manifest.json").write_text(
        json.dumps({"files": files}), encoding="utf-8")
    (protected / "redactions.jsonl").write_text(
        json.dumps({"document_id": "document_bbbbbbbb",
                    "text": "Economics\u2028research"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    assert validate_candidate_package(tmp_path)["status"] == "valid"


def test_independent_validation_uses_current_privacy_snapshot_not_stale_ledger(
        tmp_path: Path) -> None:
    candidate = tmp_path / "researcher_candidate"
    protected = tmp_path / "protected"
    checkpoint = protected / "checkpoints" / "document_aaaaaaaa"
    candidate.mkdir(parents=True); checkpoint.mkdir(parents=True)
    (candidate / "recommendation_letters.jsonl").write_text(
        '{"document_id":"document_aaaaaaaa","text":"Economics is relevant."}\n',
        encoding="utf-8",
    )
    (candidate / "entities.csv").write_text(
        "entity_id,entity_type,document_count,application_count\n",
        encoding="utf-8",
    )
    (candidate / "relationships.csv").write_text(
        "relationship_id,relationship_type,source_id,target_id,application_id,"
        "document_id,confidence,validation_status\n",
        encoding="utf-8",
    )
    files = {path.name: sha256_file(path) for path in candidate.iterdir()}
    (candidate / "manifest.json").write_text(
        json.dumps({"files": files}), encoding="utf-8")
    # Historical audit entry was superseded by the current clean artifact.
    (protected / "redactions.jsonl").write_text(
        json.dumps({"document_id": "document_aaaaaaaa", "text": "Economics"}) + "\n",
        encoding="utf-8",
    )
    (checkpoint / "privacy.json").write_text(
        json.dumps({"privacy": {}, "redactions": []}), encoding="utf-8")

    assert validate_candidate_package(tmp_path)["status"] == "valid"


def test_candidate_export_excludes_relationships_with_unexported_endpoints(
        tmp_path: Path) -> None:
    registry = EntityRegistry(tmp_path / "state" / "registry.sqlite")
    try:
        active = registry.local_entity(
            "active", "person", "applicant", "application_aaaaaaaa")
        retired = registry.local_entity(
            "retired", "person", "reference", "application_aaaaaaaa")
        registry.connection.execute(
            "UPDATE entities SET status='retired' WHERE entity_id=?", (retired,))
        registry.connection.execute(
            "INSERT INTO relationships VALUES(?,?,?,?,?,?,?,?)",
            ("relationship_aaaaaaaa", "listed_as_reference_by", retired, active,
             "application_aaaaaaaa", "document_aaaaaaaa", 0.9, "validated"),
        )
        registry.connection.commit()

        entities = registry.public_entities()
        exported_ids = {row["entity_id"] for row in entities}
        candidates = registry.public_relationships({"document_aaaaaaaa"})
        exported = [row for row in candidates
                    if row["source_id"] in exported_ids and row["target_id"] in exported_ids]

        assert len(candidates) == 1
        assert exported == []
    finally:
        registry.close()


class FakeOCR:
    def extract(self, page: object, dpi: int):
        return [("Scanned Applicant Alice", (10.0, 10.0, 200.0, 30.0), 0.99)]


def test_selective_ocr_contract(tmp_path: Path) -> None:
    pdf = tmp_path / "scan.pdf"
    document = pymupdf.open(); page = document.new_page()
    page.draw_rect(pymupdf.Rect(20, 20, 400, 700), color=(0, 0, 0))
    document.save(pdf); document.close()
    record = DocumentRecord(application_id="application_x", document_id="document_x",
                            document_type=DocumentType.LETTER, letter_index=1,
                            source_path=str(pdf), source_relative_path="app/scan.pdf",
                            source_sha256=sha256_file(pdf))
    config = config_for(tmp_path / "configuration").ocr.model_copy(update={"enabled": True})
    canonical = extract_canonical(record, config, FakeOCR())
    assert canonical.pages[0].extraction_method == "ocr"
    assert "Scanned Applicant Alice" in canonical.text

    class LowConfidenceOCR:
        def extract(self, page: object, dpi: int):
            return [("Uncertain scan", None, 0.40)]

    low = extract_canonical(record, config, LowConfidenceOCR())
    assert low.extraction_status == ValueStatus.MODEL_FAILED
    assert "ocr_below_confidence" in low.pages[0].quality_flags


def test_failed_page_ocr_recovery_preserves_native_and_blank_pages(tmp_path: Path) -> None:
    pdf = tmp_path / "mixed.pdf"
    document = pymupdf.open()
    native = document.new_page()
    native.insert_text((50, 50), "Native text remains available " * 4)
    scan = document.new_page()
    scan.draw_rect(pymupdf.Rect(20, 20, 400, 700), color=(0, 0, 0))
    document.new_page()  # truly blank, not an extraction failure
    document.save(pdf); document.close()
    record = DocumentRecord(application_id="application_x", document_id="document_mixed",
                            document_type=DocumentType.LETTER, letter_index=1,
                            source_path=str(pdf), source_relative_path="app/mixed.pdf",
                            source_sha256=sha256_file(pdf))
    config = config_for(tmp_path / "configuration").ocr.model_copy(update={"enabled": True})
    canonical = extract_canonical(record, config, FakeOCR())
    assert canonical.extraction_status == ValueStatus.FOUND
    assert canonical.pages[0].extraction_method == "native"
    assert canonical.pages[1].extraction_method == "ocr"
    assert canonical.pages[2].extraction_status == ValueStatus.NOT_FOUND
    assert "blank_page" in canonical.pages[2].quality_flags

    class FailedOCR:
        def extract(self, page: object, dpi: int):
            raise RuntimeError("protected text must not enter the log")

    failed = extract_canonical(record, config, FailedOCR())
    assert failed.extraction_status == ValueStatus.FOUND
    assert "canonical_page_unrecoverable" in failed.pages[1].quality_flags
    assert "partial_source" in failed.extraction_flags


def test_successful_page_checkpoint_prevents_repeated_ocr(tmp_path: Path) -> None:
    pdf = tmp_path / "scan.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.draw_rect(pymupdf.Rect(20, 20, 400, 700), color=(0, 0, 0))
    document.save(pdf); document.close()
    record = DocumentRecord(application_id="application_x", document_id="document_scan",
                            document_type=DocumentType.CV, source_path=str(pdf),
                            source_relative_path="app/scan.pdf", source_sha256=sha256_file(pdf))
    config = config_for(tmp_path / "configuration").ocr.model_copy(update={"enabled": True})

    class CountingOCR(FakeOCR):
        calls = 0

        def extract(self, page: object, dpi: int):
            self.calls += 1
            return super().extract(page, dpi)

    ocr = CountingOCR()
    cache = tmp_path / "page_cache"
    extract_canonical(record, config, ocr, cache, "fingerprint")
    extract_canonical(record, config, ocr, cache, "fingerprint")
    assert ocr.calls == 1


def test_truncated_cv_uses_bounded_section_contracts() -> None:
    text = "\n".join([
        "[[PAGE:1]]", "EDUCATION", "EDUCATION|Example University|PhD|Economics|2017|2022",
        "PUBLICATIONS",
        *[f"PUBLICATION|Paper {index}|journal_article|2024|Example Journal|Applicant Alice"
          for index in range(10)],
    ])
    document = privacy_document(text)
    document.document_type = DocumentType.CV

    class TruncatingBackend:
        def __init__(self):
            self.mock = MockBackend()
            self.tasks = []

        def complete(self, task, prompt, schema, max_tokens):
            self.tasks.append((task, max_tokens))
            if task == "cv":
                raise InferenceError("model_output_truncated")
            return self.mock.complete(task, prompt, schema, max_tokens)

        def close(self):
            return None

    backend = TruncatingBackend()
    result, metrics = extract_cv(document, backend, 16384, 0, 32768)
    assert len(result.publications.items) == 10
    assert metrics["section_fallback_chunk_count"] > 0
    assert metrics["publication_batch_count"] > 0
    assert all(limit <= 8192 for task, limit in backend.tasks if task != "cv")


def test_cv_candidate_ledger_segments_dense_publications() -> None:
    text = "\n".join([
        "EDUCATION", "Ph.D. Economics, Example University, 2020", "",
        "APPOINTMENTS", "Assistant Professor, Example University, 2020-present", "",
        "WORKING PAPERS",
        "1. First paper title. Working paper, 2023.",
        "continuation of the first citation",
        "2. Second paper title. Under review, 2024.",
    ])
    candidates = generate_cv_candidates("document_aaaaaaaa", text)
    assert {row.section for row in candidates} == {"education", "employment", "publications"}
    publications = [row for row in candidates if row.section == "publications"]
    assert len(publications) == 2
    batches = batch_candidates(publications, text, maximum_entries=1,
                                maximum_characters=12000)
    assert len(batches) == 2
    assert all(candidate_ids for _, _, candidate_ids in batches)


def test_failed_publication_batch_preserves_successful_cv_sections() -> None:
    text = "\n".join([
        "[[PAGE:1]]", "EDUCATION",
        "EDUCATION|Example University|PhD|Economics|2017|2022",
        "PUBLICATIONS",
        *[f"PUBLICATION|Paper {index}|journal_article|2024|Example Journal|Applicant Alice"
          for index in range(10)],
    ])
    document = privacy_document(text)
    document.document_type = DocumentType.CV

    class PartiallyFailingBackend:
        def __init__(self):
            self.mock = MockBackend()

        def complete(self, task, prompt, schema, max_tokens):
            source = prompt.rsplit("SOURCE_TEXT:\n", 1)[-1]
            if task == "cv_publications" and "Paper 8" in source:
                raise InferenceError("synthetic_batch_failure")
            return self.mock.complete(task, prompt, schema, max_tokens)

        def close(self):
            return None

    result, metrics = extract_cv(document, PartiallyFailingBackend(), 16384, 0, 32768)
    assert result.education.items
    assert len(result.publications.items) == 8
    assert result.candidate_coverage["publications"].failed_count == 2
    assert metrics["failed_chunk_count"] == 1


def test_cv_merge_does_not_pair_model_failed_with_found_confidence() -> None:
    found_empty = RawCV(
        sections=RawSections(
            education=RawEducationSection(status="found", model_confidence=0.94, items=[]),
            employment=RawEmploymentSection(status="not_found", model_confidence=0.97,
                                              items=[]),
            publications=RawPublicationSection(status="not_found", model_confidence=0.97,
                                                items=[]),
        )
    )
    failed_empty = RawCV(
        sections=RawSections(
            education=RawEducationSection(status="model_failed", model_confidence=None,
                                           items=[]),
            employment=RawEmploymentSection(status="not_found", model_confidence=0.97,
                                              items=[]),
            publications=RawPublicationSection(status="not_found", model_confidence=0.97,
                                                items=[]),
        )
    )
    merged = _merge_raw_cv([found_empty, failed_empty])
    assert merged.sections.education.status == "model_failed"
    assert merged.sections.education.model_confidence is None


def test_field_grounding_recovers_punctuation_only_difference_inside_bounds() -> None:
    text = "EDUCATION\nPh.D. in Economics, Example University\n"
    document = CanonicalDocument(
        application_id="application_aaaaaaaa", document_id="document_aaaaaaaa",
        document_type=DocumentType.CV, source_sha256="a" * 64,
        source_reference="protected", text=text,
        pages=[CanonicalPage(page=1, text=text, document_start=0, document_end=len(text),
                             extraction_method="native", extraction_status=ValueStatus.FOUND)],
        extraction_status=ValueStatus.FOUND,
    )
    raw = RawField(value="PhD in Economics", status="found", model_confidence=0.93,
                   start=10, end=26)
    field = _field(document, raw, bounds=(10, len(text)))
    assert field.status == ValueStatus.FOUND
    assert field.evidence
    assert "offset_recovered_by_bounded_normalized_match" in field.validation_flags


def test_invalid_education_sibling_is_rejected_without_losing_valid_item() -> None:
    text = "\n".join([
        "[[PAGE:1]]", "EDUCATION",
        "EDUCATION|Example University|PhD|Economics|2017|2022",
    ])
    document = privacy_document(text)
    document.document_type = DocumentType.CV

    class InvalidSiblingBackend(MockBackend):
        def complete(self, task, prompt, schema, max_tokens):
            response = super().complete(task, prompt, schema, max_tokens)
            if task == "cv_education" and response.payload["section"]["items"]:
                invalid = json.loads(json.dumps(response.payload["section"]["items"][0]))
                invalid["degree_type"].pop("model_confidence")
                response.payload["section"]["items"].append(invalid)
            return response

    result, metrics = extract_cv(document, InvalidSiblingBackend(), 16384, 0, 32768)
    assert len(result.education.items) == 1
    assert metrics["rejected_item_count"] == 1
    assert metrics["rejected_items"][0]["error_code"] == "invalid_section_item"


def test_unknown_candidate_id_is_explicitly_rejected() -> None:
    text = "\n".join([
        "[[PAGE:1]]", "EDUCATION",
        "EDUCATION|Example University|PhD|Economics|2017|2022",
    ])
    document = privacy_document(text)
    document.document_type = DocumentType.CV

    class UnknownCandidateBackend(MockBackend):
        def complete(self, task, prompt, schema, max_tokens):
            response = super().complete(task, prompt, schema, max_tokens)
            if task == "cv_education":
                for item in response.payload["section"]["items"]:
                    item["candidate_id"] = "cvcandidate_unknown"
            return response

    result, metrics = extract_cv(document, UnknownCandidateBackend(), 16384, 0, 32768)
    assert result.education.items == []
    assert any(row["error_code"] == "unknown_or_out_of_batch_candidate_id"
               for row in metrics["rejected_items"])


def test_unsupported_field_evidence_is_nulled_inside_linked_candidate() -> None:
    text = "\n".join([
        "[[PAGE:1]]", "EDUCATION",
        "EDUCATION|Example University|PhD|Economics|2017|2022",
    ])
    document = privacy_document(text)
    document.document_type = DocumentType.CV

    class UnsupportedFieldBackend(MockBackend):
        def complete(self, task, prompt, schema, max_tokens):
            response = super().complete(task, prompt, schema, max_tokens)
            if task == "cv_education":
                field = response.payload["section"]["items"][0]["institution"]
                field.update({"value": "Unsupported Institution", "start": None, "end": None})
            return response

    result, _ = extract_cv(document, UnsupportedFieldBackend(), 16384, 0, 32768)
    assert len(result.education.items) == 1
    institution = result.education.items[0].institution
    assert institution.value is None
    assert institution.status == ValueStatus.UNCERTAIN
    assert institution.null_reason == "ungrounded_value_rejected"
    assert result.candidate_coverage["education"].candidate_linked_item_count == 1


def test_oversized_cv_is_skipped_before_model_inference() -> None:
    document = privacy_document("[[PAGE:1]]\n" + ("PUBLICATION|Example entry\n" * 500))
    document.document_type = DocumentType.CV

    class Backend:
        def complete(self, task, prompt, schema, max_tokens):
            raise AssertionError("oversized document must be skipped before inference")

        def close(self):
            return None

    with pytest.raises(InferenceError, match="semantic_document_complexity_limit_exceeded"):
        extract_cv(document, Backend(), 16384, 0, 32768, maximum_chunks=1)


def test_schema_aware_package_scan_ignores_phone_like_opaque_ids(tmp_path: Path) -> None:
    package = tmp_path / "candidate"
    package.mkdir()
    (package / "cv_profiles.jsonl").write_text(json.dumps({
        "document_id": "document_947a3682734684b5c57f",
        "application_id": "application_12345678901234567890",
        "person_id": "person_12345678901234567890",
        "research_fields": [],
    }) + "\n", encoding="utf-8")
    assert _package_leaks(package, []) == []


def test_invalid_controlled_optional_value_is_suppressed() -> None:
    field = ExtractedField(value="555-111-2222", status=ValueStatus.FOUND,
                           model_confidence=0.91)
    public = public_controlled_field(field, "position_type")
    assert public["value"] is None
    assert public["status"] == "uncertain"
    assert "invalid_controlled_value_suppressed" in public["validation_flags"]


def test_ambiguous_ner_requires_explicit_local_decision(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    _, documents = inventory_stage(config)
    process_stage(config)
    record = documents[0]
    store = CheckpointStore(config.output_root / "protected", config.cache_fingerprint())
    checkpoint = store.load_metadata(record)
    artifact = store.load_artifact(checkpoint, "privacy")
    assert isinstance(artifact, dict)
    privacy = PrivacyResult.model_validate(artifact["privacy"])
    privacy.release_status = "review_required"
    privacy.reason_codes = ["ambiguous_ner_candidate_review"]
    privacy.findings = [PrivacyFinding(
        finding_type="ambiguous_ner_candidate", start=0, end=1, detector="model",
        grounded=True, disposition="review_required", model_confidence=0.8)]
    privacy.content_sha256 = None
    artifact["privacy"] = privacy.model_dump(mode="json")
    store.save_artifact(checkpoint, "privacy", artifact,
                        checkpoint.stage_fingerprints["privacy"])

    decisions = tmp_path / "ner_decisions.csv"
    decisions.write_text(
        "document_id,decision,reviewer_note\n"
        f"{record.document_id},preserve,reviewed locally\n", encoding="utf-8")
    result = apply_ner_review_stage(config, decisions)
    assert result["applied"]["preserve"] == 1
    updated = store.load_artifact(store.load_metadata(record), "privacy")
    assert PrivacyResult.model_validate(updated["privacy"]).release_status == \
        "validated_candidate"


def test_end_to_end_candidate_review_release_and_no_leak(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    originals = {path: path.read_bytes() for path in config.input_roots[0].rglob("*.pdf")}
    inventory_stage(config)
    summary = process_stage(config)
    assert summary["document_count"] == 4
    assert summary["released_document_count"] == 4
    assert summary["structured_mention_count"] > 0
    assert summary["ner_candidate_count"] == 0  # structured extraction covered this fixture
    assert summary["contextual_risk"]["blocks_document_release"] is False
    contextual = json.loads((config.output_root / "protected" / "contextual_risk" /
                             "applications.json").read_text())
    assert contextual["scope"] == "application_level_nonblocking_contextual_assessment"
    assert next(iter(contextual["applications"].values()))["status"] == \
        "not_evaluated_insufficient_cohort"
    package = export_candidate_stage(config)
    validation = validate_candidate_package(config.output_root)
    assert validation["status"] == "valid"
    evaluation = evaluate_run(config)
    assert evaluation["release_rate"] == 1.0
    researcher_text = "\n".join(path.read_text(encoding="utf-8", errors="ignore")
                                  for path in package.rglob("*") if path.is_file())
    for protected in ("Applicant Alice", "Recommender Rita", "Example University",
                      "Important Paper", "alice@example.edu", "rita@example.edu",
                      "Assistant Professor"):
        assert protected not in researcher_text
    letters = [json.loads(line) for line in
               (package / "recommendation_letters.jsonl").read_text().splitlines()]
    assert all("[[APPLICANT:" in row["text"] for row in letters)
    assert all("[[RECOMMENDER:" in row["text"] for row in letters)
    protected = (config.output_root / "protected" / "redactions.jsonl").read_text()
    assert "Applicant Alice" in protected
    assert (config.output_root / "protected").stat().st_mode & 0o777 == 0o700
    assert (config.state_root / "registry.sqlite").stat().st_mode & 0o777 == 0o600
    review = config.output_root / "protected" / "review" / "sample.csv"
    with review.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["review_decision"] = "pass"
    with review.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    finalize_review_stage(config, review)
    released = release_stage(config)
    assert (released / "manifest.json").exists()
    assert json.loads((released / "manifest.json").read_text())["release_status"] == "ready"
    for path, before in originals.items():
        assert path.read_bytes() == before


def test_export_withholds_malformed_letter_placeholder_and_reconciles_summary(
        tmp_path: Path) -> None:
    config = config_for(tmp_path)
    process_stage(config)
    _, documents = load_inventory(config)
    letter = next(row for row in documents if row.document_type == DocumentType.LETTER)
    store = CheckpointStore(config.output_root / "protected", config.cache_fingerprint())
    checkpoint = store.load_metadata(letter)
    artifact = store.load_artifact(checkpoint, "privacy")
    artifact["deidentified_text"] = "Malformed [[[PERSON:doc_person_123]]] placeholder"
    store.save_artifact(checkpoint, "privacy", artifact,
                        checkpoint.stage_fingerprints["privacy"])

    package = export_candidate_stage(config)
    documents_out = [json.loads(line) for line in
                     (package / "documents.jsonl").read_text().splitlines() if line]
    exported = next(row for row in documents_out if row["document_id"] == letter.document_id)
    assert exported["release_status"] == "withheld"
    assert exported["failure_code"] == "malformed_placeholder_syntax"
    ledger = json.loads((package / "release_ledger.json").read_text())
    assert letter.document_id in ledger["document_ids"]["withheld"]
    run_summary = json.loads((config.output_root / "metrics" / "run_summary.json").read_text())
    quality_summary = json.loads((package / "quality_summary.json").read_text())
    assert run_summary["released_document_count"] == quality_summary["released_document_count"]
    assert run_summary["withheld_document_count"] == quality_summary["withheld_document_count"]


def test_resume_reuses_released_checkpoints(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    inventory_stage(config)
    first = process_stage(config)
    mtimes = {path: path.stat().st_mtime_ns for path in
              (config.output_root / "protected" / "checkpoints").rglob("semantic.json")}
    second = process_stage(config, retry_failed=True)
    assert first["released_document_count"] == second["released_document_count"]
    assert mtimes == {path: path.stat().st_mtime_ns for path in
                      (config.output_root / "protected" / "checkpoints").rglob("semantic.json")}


def test_privacy_ready_never_runs_semantic_for_incomplete_documents(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = config_for(tmp_path)
    _, documents = inventory_stage(config)
    first = process_stage(config)
    assert first["failed_document_count"] == 0

    missing = next(record for record in documents if record.document_type == DocumentType.CV)
    store = CheckpointStore(config.output_root / "protected", config.cache_fingerprint())
    checkpoint = store.load_metadata(missing)
    for stage in ("semantic", "privacy"):
        store.artifact_path(missing.document_id, stage).unlink(missing_ok=True)
        checkpoint.stages.pop(stage, None)
        checkpoint.stage_fingerprints.pop(stage, None)
        checkpoint.artifact_checksums.pop(stage, None)
    store.save_metadata(checkpoint)

    existing = {
        path: path.stat().st_mtime_ns
        for path in (config.output_root / "protected" / "checkpoints").rglob("semantic.json")
    }

    def forbidden(*args, **kwargs):
        raise AssertionError("privacy-ready must not invoke semantic extraction")

    monkeypatch.setattr("academic_pipeline_v2.pipeline.extract_cv", forbidden)
    monkeypatch.setattr("academic_pipeline_v2.pipeline.extract_letter", forbidden)
    summary = process_stage(config, semantic_ready_only=True)

    assert summary["document_count"] == len(documents)
    assert summary["failed_document_count"] == 1
    assert summary["released_document_count"] == len(documents) - 1
    assert existing == {
        path: path.stat().st_mtime_ns
        for path in (config.output_root / "protected" / "checkpoints").rglob("semantic.json")
    }


def test_compatible_legacy_canonical_is_promoted_without_model_rerun(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    _, documents = inventory_stage(config)
    process_stage(config)
    semantic_mtimes = {path: path.stat().st_mtime_ns for path in
                       (config.output_root / "protected/checkpoints").rglob("semantic.json")}
    store = CheckpointStore(config.output_root / "protected", config.cache_fingerprint())
    for record in documents:
        checkpoint = store.load_metadata(record)
        checkpoint.stage_fingerprints["canonical"] = "compatible_legacy_version"
        store.save_metadata(checkpoint)
    process_stage(config, retry_failed=True)
    assert semantic_mtimes == {path: path.stat().st_mtime_ns for path in
                              (config.output_root / "protected/checkpoints").rglob("semantic.json")}


def test_new_run_reuses_only_checksum_verified_complete_canonical(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = config_for(tmp_path / "first")
    inventory_stage(first)
    original = extract_stage(first)
    second = first.model_copy(update={
        "output_root": tmp_path / "second" / "run",
        "state_root": tmp_path / "second" / "state",
        "reuse_canonical_from": first.output_root,
    })
    inventory_stage(second)

    def unexpected_extraction(*args, **kwargs):
        raise AssertionError("verified canonical text should be promoted without PDF extraction")

    monkeypatch.setattr("academic_pipeline_v2.pipeline.extract_canonical", unexpected_extraction)
    promoted = extract_stage(second)
    assert {row.document_id for row in promoted} == {row.document_id for row in original}
    assert all(row.extraction_status == ValueStatus.FOUND for row in promoted)


def test_v1_registry_import_is_explicit_and_idempotent(tmp_path: Path) -> None:
    registry = EntityRegistry(tmp_path / "registry.sqlite")
    payload = {"persons": {"person_existing": {"status": "active",
                                                "local_person_ids": ["app_x:applicant"],
                                                "roles": ["applicant"],
                                                "application_ids": ["app_x"],
                                                "document_ids": ["doc_x"],
                                                "identifiers": [{"identifier_type": "email",
                                                                 "value": "fictional@example.edu",
                                                                 "verified": True,
                                                                 "document_id": "doc_x"}]},
                           "retired": {"status": "retired"}}}
    preview = registry.import_v1(payload, "checksum", False)
    assert preview == {"active_people": 1, "applied": False}
    applied = registry.import_v1(payload, "checksum", True)
    assert applied["active_people"] == 1
    repeated = registry.import_v1(payload, "checksum", True)
    assert repeated["already_imported"] is True
    assert any(row["entity_id"] == "person_existing" for row in registry.public_entities())
    registry.close()


def test_vllm_is_loopback_only_and_retries_malformed_json() -> None:
    with pytest.raises(ValidationError):
        ModelConfig(base_url="https://external.example/v1")
    config = ModelConfig(base_url="http://127.0.0.1:8000/v1", max_retries=1)
    backend = VLLMBackend(config)
    backend.client.close()
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        content = "not-json" if attempts == 1 else '{"safe":true}'
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}],
                                         "usage": {"prompt_tokens": 10, "completion_tokens": 2}})

    backend.client = httpx.Client(transport=httpx.MockTransport(handler))
    response = backend.complete("test", "prompt", {"type": "object"}, 32)
    backend.close()
    assert response.payload == {"safe": True}
    assert response.retry_count == 1


def test_vllm_recovers_fenced_json() -> None:
    config = ModelConfig(base_url="http://127.0.0.1:8000/v1", max_retries=0)
    backend = VLLMBackend(config)
    backend.client.close()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {
                "content": "```json\n{\"safe\": true}\n```",
            }}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4},
        })

    backend.client = httpx.Client(transport=httpx.MockTransport(handler))
    response = backend.complete("test", "prompt", {"type": "object"}, 32)
    backend.close()
    assert response.payload == {"safe": True}


def test_vllm_reports_truncated_output_without_content_leak() -> None:
    config = ModelConfig(base_url="http://127.0.0.1:8000/v1", max_retries=0)
    backend = VLLMBackend(config)
    backend.client.close()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "length", "message": {"content": "sensitive"}}],
        })

    backend.client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(Exception, match="model_output_truncated"):
        backend.complete("test", "prompt", {"type": "object"}, 32)
    backend.close()


def test_vllm_accepts_complete_json_with_length_finish_reason() -> None:
    config = ModelConfig(base_url="http://127.0.0.1:8000/v1", max_retries=0)
    backend = VLLMBackend(config)
    backend.client.close()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "length", "message": {
                "content": "{\"safe\": true}\n   ",
            }}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4},
        })

    backend.client = httpx.Client(transport=httpx.MockTransport(handler))
    response = backend.complete("test", "prompt", {"type": "object"}, 32)
    backend.close()
    assert response.payload == {"safe": True}


def test_same_verified_recommender_email_merges_across_applications(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    make_application(config.input_roots[0], "application_002")
    inventory_stage(config)
    summary = process_stage(config)
    assert summary["released_document_count"] == 8
    registry = EntityRegistry(config.state_root / "registry.sqlite")
    rows = registry.connection.execute(
        "SELECT DISTINCT source_id,application_id FROM relationships "
        "WHERE relationship_type='wrote_recommendation_for'"
    ).fetchall()
    registry.close()
    assert len({row["source_id"] for row in rows}) == 1
    assert len({row["application_id"] for row in rows}) == 2


def test_exact_recommender_name_merges_but_conflicting_email_does_not(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    second = make_application(config.input_roots[0], "application_002")
    for application, email in ((config.input_roots[0] / "application_001", "rita.one@example.edu"),
                               (second, "rita.two@example.edu")):
        for path in application.glob("recommendation_*.pdf"):
            path.unlink()
            make_pdf(path, "Recommender Rita recommends Applicant Alice.\n" + email)
    inventory_stage(config)
    process_stage(config)
    registry = EntityRegistry(config.state_root / "registry.sqlite")
    rows = registry.connection.execute(
        "SELECT DISTINCT source_id,application_id FROM relationships "
        "WHERE relationship_type='wrote_recommendation_for'"
    ).fetchall()
    advisories = registry.connection.execute(
        "SELECT COUNT(*) count FROM identity_advisories WHERE reason_code='strong_identifier_conflict'"
    ).fetchone()["count"]
    registry.close()
    assert len({row["source_id"] for row in rows}) == 2
    assert advisories >= 1


def test_alias_scan_reports_every_repeated_occurrence() -> None:
    text = "Repeated Alias appears. Repeated Alias appears again. Repeated Alias."
    findings = [row for row in _scan(text, ["Repeated Alias"])
                if row.finding_type == "protected_alias"]
    assert len(findings) == 3
    assert [text[row.start:row.end] for row in findings] == ["Repeated Alias"] * 3


def test_alias_scan_never_matches_inside_an_unrelated_word() -> None:
    findings = [row for row in _scan("Ann wrote annually.", ["Ann"])
                if row.finding_type == "protected_alias"]
    assert len(findings) == 1


class PatternNER:
    name = "test_ner"

    def __init__(self, values: dict[str, str]):
        self.values = values

    def detect(self, text: str):
        rows = []
        for value, identifier_type in self.values.items():
            cursor = 0
            while True:
                start = text.find(value, cursor)
                if start < 0:
                    break
                rows.append(NERSpan(start, start + len(value), value, identifier_type,
                                    identifier_type, 0.98, self.name))
                cursor = start + len(value)
        return rows

    def close(self):
        return None


class CandidateBackend:
    def __init__(self, decisions: dict[str, str] | None = None):
        self.decisions = decisions or {}

    def complete(self, task, prompt, schema, max_tokens):
        assert task == "privacy_candidate"
        candidates = json.loads(prompt.rsplit("CANDIDATES_JSON:\n", 1)[1])
        rows = []
        for candidate in candidates:
            decision = self.decisions.get(candidate["text"], "replace")
            proposed = candidate["proposed_type"]
            identifier_type = "postal_address" if proposed == "location" else proposed
            rows.append({
                "candidate_id": candidate["candidate_id"], "decision": decision,
                "identifier_type": identifier_type, "model_confidence": 0.98,
                "reason_code": {"replace": "named_identifier",
                                "preserve": "generic_or_retained",
                                "review": "ambiguous"}[decision],
            })
        return ModelResponse(payload={"decisions": rows}, latency_seconds=0.01)

    def close(self):
        return None


def privacy_document(text: str) -> CanonicalDocument:
    return CanonicalDocument(
        application_id="application_x", document_id="document_x",
        document_type=DocumentType.LETTER, source_sha256="0" * 64,
        source_reference="document_x", text=text,
        pages=[CanonicalPage(page=1, text=text.split("\n", 1)[-1], document_start=11,
                             document_end=len(text), extraction_method="native",
                             extraction_status=ValueStatus.FOUND)],
        extraction_status=ValueStatus.FOUND,
    )


def test_candidate_review_schema_is_bounded_and_offset_free() -> None:
    schema = RawCandidateReview.model_json_schema()
    assert schema["properties"]["decisions"]["maxItems"] == 100
    decision = schema["$defs"]["RawCandidateDecision"]
    assert "candidate_id" in decision["required"]
    assert "start" not in decision["properties"]


def test_ner_candidate_is_classified_and_repaired_once() -> None:
    text = "[[PAGE:1]]\nSecret Alias wrote to Secret Alias."
    repaired, result, redactions, metrics = validate_privacy(
        privacy_document(text), text, [], CandidateBackend(), 256, 1, None,
        PatternNER({"Secret Alias": "person_name"}), 40)
    assert result.release_status == "validated_candidate"
    assert "Secret Alias" not in repaired
    assert len(redactions) == 2
    assert metrics["repairs"] == 1
    assert metrics["calls"] == 0
    assert metrics["ner_auto_accepted_count"] == 2


def test_classified_ner_value_expands_to_unseen_repeated_occurrence() -> None:
    class FirstOnlyNER(PatternNER):
        def detect(self, text: str):
            rows = super().detect(text)
            return rows[:1]

    text = "[[PAGE:1]]\nSecret Alias wrote to Secret Alias."
    repaired, result, redactions, _ = validate_privacy(
        privacy_document(text), text, [], CandidateBackend(), 256, 1, None,
        FirstOnlyNER({"Secret Alias": "person_name"}), 40)
    assert result.release_status == "validated_candidate"
    assert "Secret Alias" not in repaired
    assert len(redactions) == 2


def test_masked_context_scan_is_unioned_before_single_repair_batch() -> None:
    class ContextSensitiveNER:
        name = "context_sensitive"

        def detect(self, text: str):
            if "writer@example.edu" in text:
                return []
            value = "Secret Writer"
            start = text.find(value)
            return ([NERSpan(start, start + len(value), value, "person_name",
                             "PERSON", None, self.name)] if start >= 0 else [])

        def close(self):
            return None

    text = "[[PAGE:1]]\nSecret Writer writer@example.edu"
    repaired, result, redactions, metrics = validate_privacy(
        privacy_document(text), text, [], CandidateBackend(), 256, 1, None,
        ContextSensitiveNER(), 40)
    assert result.release_status == "validated_candidate"
    assert "Secret Writer" not in repaired
    assert "writer@example.edu" not in repaired
    assert metrics["repairs"] == 1
    assert len(redactions) == 2


def test_ner_candidate_can_be_preserved_without_redaction() -> None:
    text = "[[PAGE:1]]\nRiverside is a location, not a postal address."
    repaired, result, redactions, metrics = validate_privacy(
        privacy_document(text), text, [],
        CandidateBackend({"Riverside": "preserve"}), 256, 1, None,
        PatternNER({"Riverside": "location"}), 40)
    assert result.release_status == "validated_candidate"
    assert repaired == text
    assert redactions == []
    assert metrics["ner_preserved_count"] == 1


def test_ambiguous_ner_candidate_is_conservatively_replaced() -> None:
    text = "[[PAGE:1]]\nRiverside may be a location or part of an address."
    repaired, result, redactions, _ = validate_privacy(
        privacy_document(text), text, [], CandidateBackend({"Riverside": "review"}), 256, 1,
        None, PatternNER({"Riverside": "location"}), 40)
    assert result.release_status == "validated_candidate"
    assert "ambiguous_ner_candidate_review" not in result.reason_codes
    assert "Riverside" not in repaired
    assert redactions
    assert any(row.get("candidate_source") == "ambiguity_conservative"
               for row in redactions)


def test_ner_residual_is_withheld_when_repair_disabled() -> None:
    text = "[[PAGE:1]]\nVisible Person remains."
    repaired, result, redactions, _ = validate_privacy(
        privacy_document(text), text, [], CandidateBackend(), 256, 0, None,
        PatternNER({"Visible Person": "person_name"}), 40)
    assert result.release_status == "withheld"
    assert result.confirmed_finding_count == 1
    assert repaired == text
    assert redactions == []


def test_placeholder_is_not_an_ner_candidate() -> None:
    text = "[[PAGE:1]]\n[[ORG:org_example]] provided support."
    repaired, result, redactions, metrics = validate_privacy(
        privacy_document(text), text, [], CandidateBackend(), 256, 1, None,
        PatternNER({"ORG": "organization"}), 40)
    assert result.release_status == "validated_candidate"
    assert repaired == text
    assert redactions == []
    assert metrics["calls"] == 0


def test_missing_ner_backend_prevents_automatic_validation() -> None:
    text = "[[PAGE:1]]\nGeneric evaluation prose."
    repaired, result, _, _ = validate_privacy(
        privacy_document(text), text, [], CandidateBackend(), 256, 1)
    assert result.release_status == "review_required"
    assert result.reason_codes == ["ner_validation_unavailable"]
    assert repaired == text


def test_structured_field_recovers_duplicate_value_inside_parent_bounds() -> None:
    text = "[[PAGE:1]]\nExample University first.\nExample University second."
    document = privacy_document(text)
    second = text.rfind("Example University")
    field = _field(document, RawField(
        value="Example University", status="found", model_confidence=0.9,
        start=None, end=None), bounds=(second, len(text)))
    assert field.status == ValueStatus.FOUND
    assert field.evidence[0].start == second
    assert "offset_recovered_by_bounded_exact_match" in field.validation_flags


def test_model_mention_with_bad_offsets_expands_to_exact_occurrences() -> None:
    text = "[[PAGE:1]]\nNamed Person appeared. Named Person returned."
    mentions = _mentions(privacy_document(text), [RawMention(
        identifier_type="person_name", person_role="third_party", text="Named Person",
        start=999, end=1011, model_confidence=0.9)])
    model_mentions = [row for row in mentions if row.detector == "model"]
    assert len(model_mentions) == 2
    assert all(row.grounded for row in model_mentions)


def test_real_ner_requires_explicit_local_model_path() -> None:
    with pytest.raises(ValidationError):
        NERConfig(enabled=True, backend="spacy")
    value = NERConfig(enabled=True, backend="mock")
    assert value.model_path is None


def test_privacy_audit_is_protected_and_stratified(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    inventory_stage(config)
    process_stage(config)
    result = build_privacy_audit(config, per_type=2)
    path = Path(result["audit_path"])
    assert result["classification"] == "P4-sensitive-protected-only"
    assert path.stat().st_mode & 0o777 == 0o600
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert all(row["document_type"] in {"cv", "recommendation_letter"} for row in rows)
