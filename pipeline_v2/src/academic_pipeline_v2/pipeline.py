from __future__ import annotations

import json
import logging
import os
import statistics
import time
import csv
import ctypes
import gc
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from . import PIPELINE_VERSION, PROMPT_VERSION, SCHEMA_VERSION
from .checkpoints import CheckpointStore, stage_fingerprint
from .classification import classify_document
from .config import PipelineConfig
from .contextual import assess_contextual_risk
from .errors import ConfigurationError, ContractError, InferenceError, PipelineError
from .exporter import build_candidate, release_candidate, select_review_sample, validate_review
from .exporter import validate_candidate_package
from .extraction import extract_canonical
from .inference import create_backend
from .inventory import build_inventory
from .models import (
    ApplicationRecord, CVExtraction, CanonicalDocument, DocumentClassification, DocumentRecord,
    DocumentType, LetterExtraction, PrivacyResult, ValueStatus,
)
from .ner import create_ner_backend
from .privacy import apply_replacements, validate_privacy
from .registry import EntityRegistry
from .semantic import extract_cv, extract_letter
from .util import (
    atomic_json, atomic_write, ensure_private_tree, fingerprint, read_json, sha256_file,
    sha256_bytes, write_csv, write_jsonl,
)


LOG = logging.getLogger(__name__)


SEMANTIC_MAX_ATTEMPTS = 3
CANONICAL_MAX_RECOVERY_ATTEMPTS = 2
PERMANENT_SEMANTIC_FAILURES = {
    "canonical_page_unrecoverable",
    "semantic_document_complexity_limit_exceeded",
    "semantic_document_time_limit_exceeded",
}


def _release_worker_memory() -> None:
    """Return transient model/Pydantic allocations between bounded work windows."""
    gc.collect()
    try:
        libc = ctypes.CDLL("libc.so.6")
        trim = getattr(libc, "malloc_trim", None)
        if trim is not None:
            trim(0)
    except (OSError, AttributeError):
        # Non-glibc platforms can safely rely on normal garbage collection.
        pass


def _bounded_results(executor: ThreadPoolExecutor, records: list[DocumentRecord],
                     worker: Any, max_inflight: int):
    """Yield results while retaining at most ``max_inflight`` live futures."""
    iterator = iter(records)
    pending: dict[Any, DocumentRecord] = {}

    def submit_one() -> bool:
        try:
            record = next(iterator)
        except StopIteration:
            return False
        pending[executor.submit(worker, record)] = record
        return True

    for _ in range(max(1, max_inflight)):
        if not submit_one():
            break
    completed_since_trim = 0
    completed_total = 0
    last_completion = time.monotonic()
    while pending:
        done, _ = wait(pending, timeout=60, return_when=FIRST_COMPLETED)
        if not done:
            LOG.info("Scheduler heartbeat pending=%d completed=%d seconds_since_completion=%.1f",
                     len(pending), completed_total, time.monotonic() - last_completion)
            continue
        for future in done:
            record = pending.pop(future)
            yield record, future.result()
            completed_since_trim += 1
            completed_total += 1
            last_completion = time.monotonic()
            submit_one()
        if completed_since_trim >= max(1, max_inflight):
            _release_worker_memory()
            completed_since_trim = 0


def _safe_failure_code(exc: Exception) -> str:
    """Return only controlled, non-sensitive failure codes."""
    if isinstance(exc, (InferenceError, ConfigurationError, ContractError)):
        value = str(exc)
        if value and value.replace("_", "").replace("-", "").isalnum():
            return value
    return type(exc).__name__


def prepare(config: PipelineConfig) -> tuple[Path, Path]:
    protected = config.output_root / "protected"
    metrics = config.output_root / "metrics"
    for directory in (protected, protected / "checkpoints", protected / "raw_text",
                      protected / "extraction_results", protected / "source_evidence",
                      protected / "entity_mappings",
                      protected / "qa_reports", protected / "review",
                      protected / "model_responses", metrics,
                      config.state_root):
        directory.mkdir(parents=True, exist_ok=True)
    ensure_private_tree(protected)
    os.chmod(config.state_root, 0o700)
    run_identity = fingerprint({"namespace": config.namespace,
                                "input_roots": [str(path.resolve()) for path in config.input_roots]})
    state_path = protected / "run_state.json"
    if state_path.exists():
        state = read_json(state_path)
        if state.get("run_identity") != run_identity:
            raise ConfigurationError("output_root_belongs_to_different_input_collection")
    else:
        atomic_json(state_path, {"schema_version": SCHEMA_VERSION,
                                 "pipeline_version": PIPELINE_VERSION,
                                 "run_identity": run_identity})
    return protected, metrics


def inventory_stage(config: PipelineConfig) -> tuple[list[ApplicationRecord], list[DocumentRecord]]:
    protected, _ = prepare(config)
    applications, documents = build_inventory(config)
    atomic_json(protected / "inventory.json", {
        "schema_version": SCHEMA_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "applications": [row.model_dump(mode="json") for row in applications],
        "documents": [row.model_dump(mode="json") for row in documents],
    })
    LOG.info("Inventory completed applications=%d documents=%d flags=%d",
             len(applications), len(documents),
             sum(bool(row.inventory_flags) for row in applications))
    return applications, documents


def load_inventory(config: PipelineConfig) -> tuple[list[ApplicationRecord], list[DocumentRecord]]:
    path = config.output_root / "protected" / "inventory.json"
    if not path.exists():
        return inventory_stage(config)
    payload = read_json(path)
    return ([ApplicationRecord.model_validate(row) for row in payload.get("applications", [])],
            [DocumentRecord.model_validate(row) for row in payload.get("documents", [])])


def _extraction_fingerprint(config: PipelineConfig, record: DocumentRecord) -> str:
    return stage_fingerprint("canonical_text_v4_partial_page_1", record.source_sha256,
                             config.ocr.model_dump(mode="json"))


def _reusable_canonical(config: PipelineConfig, record: DocumentRecord) -> CanonicalDocument | None:
    """Load only a checksum-verified, complete canonical artifact from an earlier run."""
    previous = config.reuse_canonical_from
    if previous is None:
        return None
    root = previous / "protected" / "checkpoints" / record.document_id
    metadata_path = root / "checkpoint.json"
    artifact_path = root / "canonical.json"
    if not metadata_path.is_file() or not artifact_path.is_file():
        return None
    try:
        metadata = read_json(metadata_path)
        if metadata.get("source_sha256") != record.source_sha256:
            return None
        expected = metadata.get("artifact_checksums", {}).get("canonical")
        if not expected or sha256_file(artifact_path) != expected:
            return None
        canonical = CanonicalDocument.model_validate(read_json(artifact_path))
        if canonical.source_sha256 != record.source_sha256:
            return None
        if canonical.extraction_status != ValueStatus.FOUND:
            return None
        if any(page.extraction_status == ValueStatus.MODEL_FAILED for page in canonical.pages):
            return None
        return canonical
    except Exception:
        return None


def extract_stage(config: PipelineConfig, retry_failed: bool = False) -> list[CanonicalDocument]:
    protected, _ = prepare(config)
    _, documents = load_inventory(config)
    store = CheckpointStore(protected, config.cache_fingerprint())

    def one(record: DocumentRecord) -> CanonicalDocument | None:
        if record.duplicate_of_document_id:
            return None
        checkpoint = store.load_metadata(record)
        stage_fp = _extraction_fingerprint(config, record)
        cached = store.load_artifact(checkpoint, "canonical", CanonicalDocument, stage_fp)
        if cached is None:
            compatible = store.load_artifact(checkpoint, "canonical", CanonicalDocument)
            if (compatible is not None and compatible.extraction_status == ValueStatus.FOUND
                    and all(page.extraction_status != ValueStatus.MODEL_FAILED
                            for page in compatible.pages)):
                checkpoint.stage_fingerprints["canonical"] = stage_fp
                store.save_metadata(checkpoint)
                cached = compatible
        if cached is None:
            reusable = _reusable_canonical(config, record)
            if reusable is not None:
                store.save_artifact(checkpoint, "canonical", reusable, stage_fp)
                atomic_json(protected / "raw_text" / f"{record.document_id}.json", {
                    "document_id": record.document_id, "canonical_text": reusable.text,
                    "pages": [page.model_dump(mode="json") for page in reusable.pages],
                })
                cached = reusable
        if cached is not None:
            recovery_attempts = checkpoint.retry_counts.get("canonical", 0)
            if (cached.extraction_status.value != "model_failed" or not retry_failed
                    or recovery_attempts >= CANONICAL_MAX_RECOVERY_ATTEMPTS):
                return cached
        started = time.monotonic()
        try:
            result = extract_canonical(
                record, config.ocr,
                page_cache_dir=store.document_root(record.document_id) / "canonical_pages",
                page_cache_key=stage_fp)
            checkpoint.timings_seconds["canonical"] = time.monotonic() - started
            store.save_artifact(checkpoint, "canonical", result, stage_fp)
            if result.extraction_status.value == "model_failed":
                checkpoint.failure_stage = "canonical"
                checkpoint.failure_code = "canonical_page_unrecoverable"
                checkpoint.retry_counts["canonical"] = (
                    checkpoint.retry_counts.get("canonical", 0) + 1)
                store.save_metadata(checkpoint)
            atomic_json(protected / "raw_text" / f"{record.document_id}.json", {
                "document_id": record.document_id, "canonical_text": result.text,
                "pages": [page.model_dump(mode="json") for page in result.pages],
            })
            return result
        except Exception as exc:
            store.fail(checkpoint, "canonical", type(exc).__name__)
            LOG.error("Canonical extraction failed document_id=%s error=%s",
                      record.document_id, type(exc).__name__)
            return None

    results: list[CanonicalDocument] = []
    with ThreadPoolExecutor(max_workers=config.cpu_workers) as executor:
        futures = {executor.submit(one, record): record.document_id for record in documents}
        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                results.append(result)
    LOG.info("Canonical extraction completed successful=%d failed=%d",
             len(results), sum(not row.duplicate_of_document_id for row in documents) - len(results))
    return sorted(results, key=lambda row: row.document_id)


def _write_inventory(config: PipelineConfig, applications: list[ApplicationRecord],
                     documents: list[DocumentRecord]) -> None:
    atomic_json(config.output_root / "protected" / "inventory.json", {
        "schema_version": SCHEMA_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "applications": [row.model_dump(mode="json") for row in applications],
        "documents": [row.model_dump(mode="json") for row in documents],
    })


def _classification_fingerprint(config: PipelineConfig, canonical: CanonicalDocument) -> str:
    return stage_fingerprint("document_classification_v1", PROMPT_VERSION, config.model.model,
                             config.classification.model_dump(mode="json"),
                             canonical.source_sha256)


def classify_stage(config: PipelineConfig, backend: Any | None = None) -> tuple[
        list[ApplicationRecord], list[DocumentRecord]]:
    """Classify every distinct PDF and persist terminal, count-independent inventory metadata."""
    protected, _ = prepare(config)
    applications, documents = load_inventory(config)
    store = CheckpointStore(protected, config.cache_fingerprint())
    owned_backend = backend is None
    backend = backend or create_backend(config.model)
    by_id = {row.document_id: row for row in documents}
    classifications: dict[str, DocumentClassification] = {}
    try:
        for record in documents:
            if record.duplicate_of_document_id:
                continue
            checkpoint = store.load_metadata(record)
            canonical = store.load_artifact(checkpoint, "canonical", CanonicalDocument,
                                             _extraction_fingerprint(config, record))
            if canonical is None:
                classifications[record.document_id] = DocumentClassification(
                    application_id=record.application_id, document_id=record.document_id,
                    document_type=DocumentType.OTHER, confidence=1.0,
                    source="deterministic", reason_code="canonical_unavailable")
                continue
            stage_fp = _classification_fingerprint(config, canonical)
            cached = store.load_artifact(checkpoint, "classification",
                                         DocumentClassification, stage_fp)
            if cached is None:
                try:
                    cached, metrics = classify_document(
                        record, canonical, backend, config.classification)
                    checkpoint.metrics["classification"] = metrics
                    store.save_artifact(checkpoint, "classification", cached, stage_fp)
                except Exception as exc:
                    LOG.error("Document classification failed document_id=%s error=%s",
                              record.document_id, type(exc).__name__)
                    cached = DocumentClassification(
                        application_id=record.application_id, document_id=record.document_id,
                        document_type=DocumentType.OTHER, confidence=1.0,
                        source="deterministic", reason_code="classification_failed_excluded")
                    store.save_artifact(checkpoint, "classification", cached, stage_fp)
            classifications[record.document_id] = cached

        for record in documents:
            if record.duplicate_of_document_id:
                original = classifications.get(record.duplicate_of_document_id)
                if original is None:
                    record.document_type = DocumentType.OTHER
                    record.classification_confidence = 1.0
                    record.classification_source = "duplicate"
                    record.classification_status = "excluded"
                else:
                    record.document_type = original.document_type
                    record.classification_confidence = original.confidence
                    record.classification_source = "duplicate"
                    record.classification_status = "excluded"
                classifications[record.document_id] = DocumentClassification(
                    application_id=record.application_id,
                    document_id=record.document_id,
                    document_type=record.document_type,
                    confidence=record.classification_confidence or 1.0,
                    source="duplicate", reason_code="exact_pdf_duplicate",
                    duplicate_of_document_id=record.duplicate_of_document_id)
                record.classification_reason_code = "exact_pdf_duplicate"
                continue
            result = classifications[record.document_id]
            record.document_type = result.document_type
            record.classification_confidence = result.confidence
            record.classification_source = result.source
            record.classification_status = (
                "excluded" if result.document_type == DocumentType.OTHER else "classified")
            record.classification_reason_code = result.reason_code

        for application in applications:
            rows = sorted((row for row in documents if row.application_id == application.application_id),
                          key=lambda row: row.source_relative_path.casefold())
            distinct = [row for row in rows if not row.duplicate_of_document_id]
            cvs = [row for row in distinct if row.document_type == DocumentType.CV]
            letters = [row for row in distinct if row.document_type == DocumentType.LETTER]
            others = [row for row in distinct if row.document_type == DocumentType.OTHER]
            for index, row in enumerate(cvs, 1):
                row.cv_version_index = index
                row.letter_index = None
            for index, row in enumerate(letters, 1):
                row.letter_index = index
                row.cv_version_index = None
            application.discovered_cv_count = sum(
                row.document_type == DocumentType.CV for row in rows)
            application.distinct_cv_count = len(cvs)
            application.recommendation_letter_count = len(letters)
            application.other_document_count = len(others)
            flags = set(application.inventory_flags)
            if not cvs:
                flags.add("missing_classified_cv")
            if len(cvs) > 1:
                flags.add("multiple_distinct_cvs")
            if len(letters) != 3:
                flags.add("variable_recommendation_letter_count")
            if others:
                flags.add("other_documents_excluded")
            application.inventory_flags = sorted(flags)
            application.status = "inventory_flagged" if flags else "inventoried"
            for row in rows:
                row.inventory_flags = list(application.inventory_flags)
        _write_inventory(config, applications, documents)
        atomic_json(protected / "document_classifications.json", {
            "schema_version": SCHEMA_VERSION,
            "documents": [row.model_dump(mode="json") for row in classifications.values()],
        })
        LOG.info("Classification completed cv=%d letters=%d other=%d duplicates=%d",
                 sum(row.document_type == DocumentType.CV and not row.duplicate_of_document_id
                     for row in documents),
                 sum(row.document_type == DocumentType.LETTER and not row.duplicate_of_document_id
                     for row in documents),
                 sum(row.document_type == DocumentType.OTHER and not row.duplicate_of_document_id
                     for row in documents),
                 sum(bool(row.duplicate_of_document_id) for row in documents))
        return applications, documents
    finally:
        if owned_backend:
            backend.close()


def _semantic_fingerprint(config: PipelineConfig, canonical: CanonicalDocument) -> str:
    stage_name = ("semantic_cv_v6_candidate_contract_1"
                  if canonical.document_type == DocumentType.CV
                  else "semantic_v4_section_batches_1")
    return stage_fingerprint(stage_name, PROMPT_VERSION, config.model.model,
                             config.model.backend, {
                                 "context_length": config.model.context_length,
                                 "cv_max_tokens": config.model.cv_max_tokens,
                                 "letter_max_tokens": config.model.letter_max_tokens,
                                 "publication_batch_entries":
                                     config.model.publication_batch_entries,
                                 "publication_batch_characters":
                                     config.model.publication_batch_characters,
                                 "letter_chunk_characters": config.model.letter_chunk_characters,
                             }, sha256_file(
                                 config.output_root / "protected" / "checkpoints" /
                                 canonical.document_id / "canonical.json"))


def _privacy_fingerprint(config: PipelineConfig, semantic_fp: str,
                         resolved: dict[str, Any]) -> str:
    policy = yaml.safe_load(config.privacy.policy_path.read_text(encoding="utf-8"))
    return stage_fingerprint("privacy_v5_retain_journals_1", semantic_fp, config.model.model,
                             fingerprint(policy), config.ner.model_dump(mode="json"),
                             resolved.get("mention_map", {}))


def _structured_mention_count(extraction: CVExtraction | LetterExtraction | None) -> int:
    """Count CV privacy fields even when a compatible cached artifact predates provenance labels."""
    if not isinstance(extraction, CVExtraction):
        return 0
    fields = []
    for item in extraction.education.items:
        fields.append(item.institution)
    for item in extraction.employment.items:
        fields.extend((item.organization, item.original_title))
    for item in extraction.publications.items:
        fields.extend((item.title, item.doi, item.venue))
        fields.extend(author.name for author in item.authors)
    return len({(field.evidence[0].start, field.evidence[0].end)
                for field in fields if field.value is not None and field.evidence})


def _contextual_signature(extraction: CVExtraction | LetterExtraction | None) -> list[str]:
    if not isinstance(extraction, CVExtraction):
        return []
    values = {
        " ".join(str(field.value).casefold().split())
        for field in extraction.research_fields + extraction.research_methods
        if field.status == ValueStatus.FOUND and field.value
    }
    return sorted(value for value in values if value)


class _CanonicalArtifacts:
    """Load canonical artifacts on demand instead of retaining the corpus in RAM."""

    def __init__(self, config: PipelineConfig, documents: list[DocumentRecord]):
        self.config = config
        self.records = {record.document_id: record for record in documents}
        self.store = CheckpointStore(config.output_root / "protected",
                                     config.cache_fingerprint())

    def get(self, document_id: str) -> CanonicalDocument | None:
        record = self.records.get(document_id)
        if record is None:
            return None
        checkpoint = self.store.load_metadata(record)
        value = self.store.load_artifact(
            checkpoint, "canonical", CanonicalDocument,
            _extraction_fingerprint(self.config, record),
        )
        return value.model_copy(update={"document_type": record.document_type,
                                        "letter_index": record.letter_index}) if value else None


def _load_canonicals(config: PipelineConfig,
                     documents: list[DocumentRecord]) -> _CanonicalArtifacts:
    return _CanonicalArtifacts(config, documents)


def _load_semantic_artifact(config: PipelineConfig, store: CheckpointStore,
                            record: DocumentRecord,
                            canonical: CanonicalDocument) -> CVExtraction | LetterExtraction | None:
    checkpoint = store.load_metadata(record)
    model_type = CVExtraction if record.document_type == DocumentType.CV else LetterExtraction
    return store.load_artifact(checkpoint, "semantic", model_type,
                               _semantic_fingerprint(config, canonical))


def _reusable_letter_semantic(config: PipelineConfig, record: DocumentRecord,
                              canonical: CanonicalDocument,
                              stage_fp: str) -> LetterExtraction | None:
    """Import a compatible, checksum-verified letter extraction into a new run.

    CV artifacts are deliberately never imported here because V2.2 changes the CV contract.
    """
    previous = config.reuse_semantic_from
    if previous is None or record.document_type != DocumentType.LETTER:
        return None
    root = previous / "protected" / "checkpoints" / record.document_id
    metadata_path = root / "checkpoint.json"
    artifact_path = root / "semantic.json"
    if not metadata_path.is_file() or not artifact_path.is_file():
        return None
    try:
        metadata = read_json(metadata_path)
        if metadata.get("source_sha256") != record.source_sha256:
            return None
        if metadata.get("stage_fingerprints", {}).get("semantic") != stage_fp:
            return None
        expected = metadata.get("artifact_checksums", {}).get("semantic")
        if not expected or sha256_file(artifact_path) != expected:
            return None
        extraction = LetterExtraction.model_validate(read_json(artifact_path))
        if extraction.document_id != record.document_id:
            return None
        return extraction
    except Exception:
        return None


def process_stage(config: PipelineConfig, retry_failed: bool = False,
                  semantic_ready_only: bool = False) -> dict[str, Any]:
    protected, metrics = prepare(config)
    applications, documents = load_inventory(config)
    # Delivery-first mode intentionally freezes canonical and semantic state. It exists so
    # an expensive or pathological semantic tail cannot prevent privacy validation and
    # packaging of documents that already have compatible semantic artifacts.
    if not semantic_ready_only:
        extract_stage(config, retry_failed=retry_failed)
    backend = create_backend(config.model)
    applications, documents = classify_stage(config, backend)
    canonicals = _load_canonicals(config, documents)
    store = CheckpointStore(protected, config.cache_fingerprint())
    ner_backend = create_ner_backend(config.ner)
    semantic_ids: set[str] = set()
    semantic_metrics: dict[str, dict[str, Any]] = {}

    def semantic_one(record: DocumentRecord) -> tuple[str, str, dict[str, Any]]:
        canonical = canonicals.get(record.document_id)
        if canonical is None:
            return "failed", record.document_id, {}
        checkpoint = store.load_metadata(record)
        failed_pages = [page for page in canonical.pages
                        if page.extraction_status == ValueStatus.MODEL_FAILED]
        if canonical.extraction_status.value == "model_failed" or (
                record.document_type == DocumentType.LETTER and failed_pages):
            if not (checkpoint.failure_stage == "semantic"
                    and checkpoint.failure_code == "canonical_page_unrecoverable"):
                store.fail(checkpoint, "semantic", "canonical_page_unrecoverable")
            LOG.error("Semantic extraction blocked document_id=%s code=%s",
                      record.document_id, "canonical_page_unrecoverable")
            return "permanent_failure", record.document_id, {}
        stage_fp = _semantic_fingerprint(config, canonical)
        model_type = CVExtraction if record.document_type == DocumentType.CV else LetterExtraction
        cached = store.load_artifact(checkpoint, "semantic", model_type, stage_fp)
        cached_failed = False
        if isinstance(cached, CVExtraction):
            cached_failed = any(section.status.value == "model_failed" for section in
                                (cached.education, cached.employment, cached.publications))
        elif isinstance(cached, LetterExtraction):
            cached_failed = cached.extraction_status.value == "model_failed"
        if cached is not None and (not retry_failed or not cached_failed):
            return "cached", record.document_id, {
                **checkpoint.metrics.get("semantic", {}), "cached": True,
            }
        reusable_letter = _reusable_letter_semantic(
            config, record, canonical, stage_fp) if cached is None else None
        if reusable_letter is not None:
            reuse_metrics = {"calls": 0, "repairs": 0, "input_tokens": 0,
                             "output_tokens": 0, "inference_seconds": 0.0,
                             "reused_from_compatible_run": True}
            checkpoint.metrics["semantic"] = reuse_metrics
            store.save_artifact(checkpoint, "semantic", reusable_letter, stage_fp)
            atomic_json(protected / "extraction_results" / f"{record.document_id}.json",
                        reusable_letter)
            atomic_json(protected / "source_evidence" / f"{record.document_id}.json", {
                "document_id": record.document_id,
                "source_sha256": record.source_sha256,
                "mentions": [mention.model_dump(mode="json")
                             for mention in reusable_letter.mentions],
            })
            return "saved", record.document_id, reuse_metrics
        started = time.monotonic()
        try:
            if record.document_type == DocumentType.CV:
                result, model_metrics = extract_cv(canonical, backend,
                                                   config.model.cv_max_tokens,
                                                   config.privacy.maximum_repairs,
                                                   config.model.context_length,
                                                   config.model.store_raw_responses,
                                                   config.model.document_stage_timeout_seconds,
                                                   publication_batch_characters=
                                                   config.model.publication_batch_characters,
                                                   publication_batch_entries=
                                                   config.model.publication_batch_entries,
                                                   part_cache_dir=store.document_root(
                                                       record.document_id) / "semantic_parts",
                                                   cache_fingerprint=stage_fp)
            else:
                result, model_metrics = extract_letter(canonical, backend,
                                                       config.model.letter_max_tokens,
                                                       config.model.context_length,
                                                       config.model.store_raw_responses,
                                                       config.model.document_stage_timeout_seconds,
                                                       letter_chunk_characters=
                                                       config.model.letter_chunk_characters,
                                                       part_cache_dir=store.document_root(
                                                           record.document_id) / "semantic_parts",
                                                       cache_fingerprint=stage_fp)
                if result.extraction_status.value == "model_failed":
                    raise InferenceError("semantic_model_failed")
            raw_responses = model_metrics.pop("_raw_responses", [])
            candidate_ledger = model_metrics.pop("_candidate_ledger", [])
            if candidate_ledger:
                atomic_json(protected / "candidate_ledgers" /
                            f"{record.document_id}.json", {
                                "document_id": record.document_id,
                                "source_sha256": record.source_sha256,
                                "candidates": candidate_ledger,
                            })
            if config.model.store_raw_responses:
                atomic_json(protected / "model_responses" /
                            f"{record.document_id}.semantic.json",
                            {"document_id": record.document_id, "responses": raw_responses})
            checkpoint.timings_seconds["semantic"] = time.monotonic() - started
            checkpoint.metrics["semantic"] = model_metrics
            store.save_artifact(checkpoint, "semantic", result, stage_fp)
            atomic_json(protected / "extraction_results" / f"{record.document_id}.json", result)
            atomic_json(protected / "source_evidence" / f"{record.document_id}.json", {
                "document_id": record.document_id,
                "source_sha256": record.source_sha256,
                "mentions": [mention.model_dump(mode="json") for mention in result.mentions],
            })
            return "saved", record.document_id, model_metrics
        except Exception as exc:
            code = _safe_failure_code(exc)
            if isinstance(exc, ValidationError):
                safe_issues = [{"location": [str(part) for part in row["loc"]],
                                "type": row["type"]}
                               for row in exc.errors(include_url=False, include_context=False,
                                                     include_input=False)]
                checkpoint.metrics["semantic_validation_issues"] = safe_issues
                LOG.error("Semantic conversion validation failed document_id=%s issues=%s",
                          record.document_id,
                          json.dumps(safe_issues, separators=(",", ":")))
            store.fail(checkpoint, "semantic", code)
            LOG.error("Semantic extraction failed document_id=%s error=%s code=%s",
                      record.document_id, type(exc).__name__, code)
            return "failed", record.document_id, {}

    new_records: list[DocumentRecord] = []
    retry_records: list[DocumentRecord] = []
    permanent_records: list[DocumentRecord] = []
    semantic_documents = [row for row in documents
                          if row.document_type in {DocumentType.CV, DocumentType.LETTER}
                          and not row.duplicate_of_document_id]
    for record in semantic_documents:
        checkpoint = store.load_metadata(record)
        if checkpoint.stages.get("semantic") == "completed":
            semantic_ids.add(record.document_id)
            semantic_metrics[record.document_id] = {
                **checkpoint.metrics.get("semantic", {}), "cached": True,
            }
        elif (checkpoint.failure_stage == "semantic"
              and checkpoint.failure_code in PERMANENT_SEMANTIC_FAILURES):
            permanent_records.append(record)
        elif checkpoint.failure_stage == "semantic":
            attempts = checkpoint.retry_counts.get("semantic", 0)
            if retry_failed and attempts < SEMANTIC_MAX_ATTEMPTS:
                retry_records.append(record)
            else:
                permanent_records.append(record)
        else:
            new_records.append(record)

    # Untouched documents always precede repeat failures. This prevents a small set of
    # pathological documents from consuming every resume cycle.
    def semantic_priority(record: DocumentRecord) -> tuple[int, int, str]:
        # Letters and smaller artifacts produce useful coverage quickly. Large CVs are
        # attempted later and are bounded inside semantic extraction.
        canonical_path = store.artifact_path(record.document_id, "canonical")
        artifact_size = canonical_path.stat().st_size if canonical_path.exists() else 0
        type_priority = 0 if record.document_type == DocumentType.LETTER else 1
        return type_priority, artifact_size, record.document_id

    semantic_work = ([] if semantic_ready_only else
                     sorted(new_records, key=semantic_priority) +
                     sorted(retry_records, key=semantic_priority))
    attempted = saved = failed = permanent = 0
    if semantic_ready_only:
        LOG.info(
            "Privacy-ready mode semantic calls disabled cached=%d excluded=%d",
            len(semantic_ids), len(new_records) + len(retry_records) + len(permanent_records),
        )
    LOG.info(
        "Semantic scheduler starting cached=%d new=%d retryable=%d exhausted=%d max_inflight=%d",
        len(semantic_ids), len(new_records), len(retry_records), len(permanent_records),
        config.model.max_inflight,
    )
    with ThreadPoolExecutor(max_workers=config.model.max_inflight) as executor:
        for _, value in _bounded_results(
                executor, semantic_work, semantic_one, config.model.max_inflight):
            attempted += 1
            outcome, document_id, model_metrics = value
            if outcome in {"saved", "cached"}:
                semantic_ids.add(document_id)
                semantic_metrics[document_id] = model_metrics
                saved += outcome == "saved"
            elif outcome == "permanent_failure":
                permanent += 1
            else:
                failed += 1
            if attempted % 25 == 0 or attempted == len(semantic_work):
                LOG.info(
                    "Semantic progress attempted=%d saved=%d failed=%d permanent=%d remaining=%d",
                    attempted, saved, failed, permanent, len(semantic_work) - attempted,
                )
    _release_worker_memory()

    # Choose one deterministic primary CV only after semantic quality is known. All distinct
    # versions remain available; this flag prevents accidental double-counting in analysis.
    for application in applications:
        candidates: list[tuple[tuple[int, int, float, int, str], DocumentRecord]] = []
        for record in documents:
            if (record.application_id != application.application_id
                    or record.document_type != DocumentType.CV
                    or record.duplicate_of_document_id):
                continue
            record.is_primary_cv = False
            canonical = canonicals.get(record.document_id)
            extraction = (_load_semantic_artifact(config, store, record, canonical)
                          if canonical is not None else None)
            if not isinstance(extraction, CVExtraction):
                continue
            sections = (extraction.education, extraction.employment, extraction.publications)
            found_sections = sum(section.status == ValueStatus.FOUND for section in sections)
            grounded_items = sum(len(section.items) for section in sections)
            quality_flags = len(extraction.extraction_flags)
            score = (found_sections, grounded_items,
                     record.classification_confidence or 0.0, -quality_flags,
                     record.document_id)
            candidates.append((score, record))
        if candidates:
            # Stable document ID is a final tie-break; all earlier components are quality based.
            selected = max(candidates, key=lambda row: row[0])[1]
            selected.is_primary_cv = True
            application.primary_cv_document_id = selected.document_id
            application.inventory_flags = [flag for flag in application.inventory_flags
                                           if flag != "no_successful_cv_extraction"]
        else:
            application.primary_cv_document_id = None
            if application.distinct_cv_count and "no_successful_cv_extraction" not in \
                    application.inventory_flags:
                application.inventory_flags.append("no_successful_cv_extraction")
                application.inventory_flags.sort()
                application.status = "inventory_flagged"
    _write_inventory(config, applications, documents)

    registry = EntityRegistry(config.state_root / "registry.sqlite")
    processed: list[dict[str, Any]] = []
    redactions: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    try:
        for record in semantic_documents:
            canonical = canonicals.get(record.document_id)
            extraction = (_load_semantic_artifact(config, store, record, canonical)
                          if canonical is not None else None)
            if canonical is None or extraction is None:
                continue
            resolved = registry.resolve_document(canonical, extraction)
            atomic_json(protected / "entity_mappings" / f"{record.document_id}.json", resolved)
            del resolved, extraction, canonical
        _release_worker_memory()

        def privacy_one(record: DocumentRecord) -> dict[str, Any] | None:
            canonical = canonicals.get(record.document_id)
            extraction = (_load_semantic_artifact(config, store, record, canonical)
                          if canonical is not None else None)
            resolved_path = protected / "entity_mappings" / f"{record.document_id}.json"
            resolved = read_json(resolved_path) if resolved_path.exists() else None
            if canonical is None or extraction is None or resolved is None:
                return None
            checkpoint = store.load_metadata(record)
            semantic_fp = _semantic_fingerprint(config, canonical)
            stage_fp = _privacy_fingerprint(config, semantic_fp, resolved)
            cached = store.load_artifact(checkpoint, "privacy", None, stage_fp)
            cached_privacy = (PrivacyResult.model_validate(cached["privacy"])
                              if cached is not None else None)
            # A completed privacy decision is authoritative for this stage fingerprint.
            # Resume must not repeatedly spend model calls on the same withheld artifact;
            # explicit review/repair commands handle those cases.
            if cached is not None:
                return {"document": record, "canonical": None, "extraction": None,
                        "resolved": resolved, "page_count": len(canonical.pages),
                        "ocr_page_count": sum(page.extraction_method == "ocr"
                                              for page in canonical.pages),
                        "structured_mention_count": _structured_mention_count(extraction),
                        "contextual_signature": _contextual_signature(extraction),
                        "privacy": cached_privacy,
                        "deidentified_text": cached.get("deidentified_text", ""),
                        "redactions": cached.get("redactions", []),
                        "processing_status": "completed", "extraction_status": "completed",
                        "privacy_metrics": {**checkpoint.metrics.get("privacy", {}),
                                            "cached": True}}
            started = time.monotonic()
            try:
                # A retry always starts from canonical text plus authoritative semantic
                # substitutions. Never feed a prior privacy-repair artifact into another run.
                deidentified, document_redactions = apply_replacements(
                    canonical, extraction.mentions)
                deidentified, privacy, document_redactions, privacy_metrics = validate_privacy(
                    canonical, deidentified, document_redactions, backend,
                    config.model.qa_max_tokens, config.privacy.maximum_repairs,
                    yaml.safe_load(config.privacy.policy_path.read_text(encoding="utf-8")),
                    ner_backend, config.ner.candidates_per_call,
                )
                raw_responses = privacy_metrics.pop("_raw_responses", [])
                if config.model.store_raw_responses:
                    atomic_json(protected / "model_responses" /
                                f"{record.document_id}.privacy.json",
                                {"document_id": record.document_id, "responses": raw_responses})
                artifact = {"privacy": privacy.model_dump(mode="json"),
                            # Protected evidence for auditing; never an input to a later retry.
                            "deidentified_text": deidentified,
                            "redactions": document_redactions}
                checkpoint.timings_seconds["privacy"] = time.monotonic() - started
                checkpoint.metrics["privacy"] = privacy_metrics
                store.save_artifact(checkpoint, "privacy", artifact, stage_fp)
                atomic_json(protected / "qa_reports" / f"{record.document_id}.json",
                            privacy.model_dump(mode="json"))
                return {"document": record, "canonical": None, "extraction": None,
                        "resolved": resolved, "privacy": privacy,
                        "page_count": len(canonical.pages),
                        "ocr_page_count": sum(page.extraction_method == "ocr"
                                              for page in canonical.pages),
                        "structured_mention_count": _structured_mention_count(extraction),
                        "contextual_signature": _contextual_signature(extraction),
                        "deidentified_text": artifact["deidentified_text"],
                        "redactions": document_redactions, "processing_status": "completed",
                        "extraction_status": "completed", "privacy_metrics": privacy_metrics}
            except Exception as exc:
                code = _safe_failure_code(exc)
                store.fail(checkpoint, "privacy", code)
                LOG.error("Privacy validation failed document_id=%s error=%s code=%s",
                          record.document_id, type(exc).__name__, code)
                return None

        with ThreadPoolExecutor(max_workers=config.model.max_inflight) as executor:
            privacy_attempted = 0
            for _, row in _bounded_results(
                    executor, semantic_documents, privacy_one, config.model.max_inflight):
                privacy_attempted += 1
                if row:
                    processed.append(row)
                if privacy_attempted % 25 == 0 or privacy_attempted == len(semantic_documents):
                    LOG.info("Privacy progress attempted=%d completed=%d remaining=%d",
                             privacy_attempted, len(processed),
                             len(semantic_documents) - privacy_attempted)
        _release_worker_memory()

        processed_ids = {row["document"].document_id for row in processed}
        for record in documents:
            if record.document_id in processed_ids:
                continue
            checkpoint = store.load_metadata(record)
            excluded = bool(record.duplicate_of_document_id) or record.document_type in {
                DocumentType.OTHER, DocumentType.UNCLASSIFIED}
            reason = ("duplicate_document" if record.duplicate_of_document_id else
                      "excluded_other_document" if excluded else "processing_failed")
            privacy = PrivacyResult(
                application_id=record.application_id, document_id=record.document_id,
                release_status="withheld", reason_codes=[reason],
            )
            processed.append({"document": record, "canonical": None,
                              "extraction": None, "resolved": {},
                              "privacy": privacy, "deidentified_text": "", "redactions": [],
                              "page_count": 0, "ocr_page_count": 0,
                              "structured_mention_count": 0, "contextual_signature": [],
                              "processing_status": "excluded" if excluded else "failed",
                              "extraction_status": "not_applicable" if excluded else
                              ("failed" if record.document_id not in semantic_ids else "completed"),
                              "failure_code": reason if excluded else checkpoint.failure_code})
        processed.sort(key=lambda row: row["document"].document_id)
        redactions = [redaction for row in processed for redaction in row.get("redactions", [])]
        write_jsonl(protected / "redactions.jsonl", redactions, 0o600)
        redaction_fields = sorted({key for row in redactions for key in row}) or ["redaction_id"]
        write_csv(protected / "redactions.csv", redaction_fields, redactions, 0o600)
        for row in processed:
            document_id = row["document"].document_id
            checkpoint = store.load_metadata(row["document"])
            classification_row = checkpoint.metrics.get("classification", {})
            semantic_row = semantic_metrics.get(document_id, {})
            privacy_row = row.get("privacy_metrics", {})
            timing_rows.append({
                "application_id": row["document"].application_id,
                "document_id": document_id,
                "document_type": row["document"].document_type.value,
                "page_count": row.get("page_count", 0),
                "ocr_page_count": row.get("ocr_page_count", 0),
                "canonical_seconds": checkpoint.timings_seconds.get("canonical", 0.0),
                "classification_seconds": classification_row.get("inference_seconds", 0.0),
                "semantic_seconds": checkpoint.timings_seconds.get("semantic", 0.0),
                "privacy_seconds": checkpoint.timings_seconds.get("privacy", 0.0),
                "model_inference_seconds": (classification_row.get("inference_seconds", 0.0)
                                            + semantic_row.get("inference_seconds", 0.0)
                                            + privacy_row.get("inference_seconds", 0.0)),
                "input_tokens": (classification_row.get("input_tokens", 0)
                                 + semantic_row.get("input_tokens", 0)
                                 + privacy_row.get("input_tokens", 0)),
                "output_tokens": (classification_row.get("output_tokens", 0)
                                  + semantic_row.get("output_tokens", 0)
                                  + privacy_row.get("output_tokens", 0)),
                "model_calls": (classification_row.get("calls", 0)
                                + semantic_row.get("calls", 0)
                                + privacy_row.get("calls", 0)),
                "repair_count": semantic_row.get("repairs", 0) + privacy_row.get("repairs", 0),
                "structured_mention_count": row.get("structured_mention_count", 0),
                "ner_backend": privacy_row.get("ner_backend", "none"),
                "ner_candidate_count": privacy_row.get("ner_candidate_count", 0),
                "ner_final_candidate_count": privacy_row.get("ner_final_candidate_count", 0),
                "ner_preserved_count": privacy_row.get("ner_preserved_count", 0),
                "ner_auto_accepted_count": privacy_row.get("ner_auto_accepted_count", 0),
                "status": row["processing_status"], "release_status": row["privacy"].release_status,
                "failure_code": row.get("failure_code"),
            })
        write_jsonl(metrics / "document_timings.jsonl", timing_rows, 0o600)
        fields = list(timing_rows[0]) if timing_rows else ["document_id"]
        write_csv(metrics / "document_timings.csv", fields, timing_rows, 0o600)
        summary = summarize(processed, timing_rows)
        contextual_summary = assess_contextual_risk(
            applications, processed, protected / "contextual_risk")
        summary["contextual_risk"] = contextual_summary
        atomic_json(metrics / "run_summary.json", summary)
        atomic_json(protected / "processed_index.json", {
            "schema_version": SCHEMA_VERSION,
            "document_ids": [row["document"].document_id for row in processed],
            "summary": summary,
        })
        LOG.info("Processing completed documents=%d validated=%d review_required=%d withheld=%d",
                 len(processed), summary["released_document_count"],
                 summary["review_required_document_count"],
                 summary["withheld_document_count"])
        return summary
    finally:
        registry.close()
        ner_backend.close()
        backend.close()
        ensure_private_tree(protected)


def summarize(processed: list[dict[str, Any]], timings: list[dict[str, Any]]) -> dict[str, Any]:
    released = sum(row["privacy"].release_status == "validated_candidate" for row in processed)
    review_required = sum(row["privacy"].release_status == "review_required" for row in processed)
    excluded = sum(row["processing_status"] == "excluded" for row in processed)
    withheld = sum(row["privacy"].release_status == "withheld"
                   and row["processing_status"] != "excluded" for row in processed)
    totals = [sum(float(row.get(key, 0.0)) for key in
                  ("canonical_seconds", "classification_seconds", "semantic_seconds",
                   "privacy_seconds")) for row in timings]
    ordered = sorted(totals)
    def percentile(percent: float) -> float:
        if not ordered:
            return 0.0
        index = min(len(ordered) - 1, max(0, int((len(ordered) - 1) * percent + 0.999)))
        return ordered[index]
    total_seconds = sum(totals)
    pages = sum(int(row.get("page_count", 0)) for row in timings)
    return {
        "schema_version": SCHEMA_VERSION, "document_count": len(processed),
        "released_document_count": released,
        "review_required_document_count": review_required,
        "withheld_document_count": withheld,
        "excluded_document_count": excluded,
        "failed_document_count": sum(row["processing_status"] == "failed" for row in processed),
        "mean_document_seconds": statistics.fmean(totals) if totals else 0.0,
        "median_document_seconds": statistics.median(totals) if totals else 0.0,
        "p90_document_seconds": percentile(0.90),
        "p95_document_seconds": percentile(0.95),
        "pages_per_minute": pages / (total_seconds / 60) if total_seconds else 0.0,
        "documents_per_hour": len(timings) / (total_seconds / 3600) if total_seconds else 0.0,
        "model_call_count": sum(int(row.get("model_calls", 0)) for row in timings),
        "input_token_count": sum(int(row.get("input_tokens", 0)) for row in timings),
        "output_token_count": sum(int(row.get("output_tokens", 0)) for row in timings),
        "repair_count": sum(int(row.get("repair_count", 0)) for row in timings),
        "structured_mention_count": sum(
            int(row.get("structured_mention_count", 0)) for row in timings),
        "ner_candidate_count": sum(int(row.get("ner_candidate_count", 0)) for row in timings),
        "ner_final_candidate_count": sum(
            int(row.get("ner_final_candidate_count", 0)) for row in timings),
        "ner_preserved_count": sum(int(row.get("ner_preserved_count", 0)) for row in timings),
        "ner_auto_accepted_count": sum(
            int(row.get("ner_auto_accepted_count", 0)) for row in timings),
        "peak_gpu_vram_bytes": None,
        "peak_gpu_vram_note": "Collect from the colocated vLLM server metrics on the restricted host",
    }


def load_processed(config: PipelineConfig) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    applications, documents = load_inventory(config)
    protected = config.output_root / "protected"
    store = CheckpointStore(protected, config.cache_fingerprint())
    registry = EntityRegistry(config.state_root / "registry.sqlite")
    rows: list[dict[str, Any]] = []
    try:
        for record in documents:
            checkpoint = store.load_metadata(record)
            if record.duplicate_of_document_id or record.document_type not in {
                    DocumentType.CV, DocumentType.LETTER}:
                reason = ("duplicate_document" if record.duplicate_of_document_id else
                          "excluded_other_document")
                excluded_canonical = (None if record.duplicate_of_document_id else
                    store.load_artifact(checkpoint, "canonical", CanonicalDocument,
                                        _extraction_fingerprint(config, record)))
                excluded_pages = len(excluded_canonical.pages) if excluded_canonical else 0
                excluded_ocr = (sum(page.extraction_method == "ocr"
                                    for page in excluded_canonical.pages)
                                if excluded_canonical else 0)
                privacy = PrivacyResult(
                    application_id=record.application_id,
                    document_id=record.document_id,
                    release_status="withheld", reason_codes=[reason])
                rows.append({"document": record, "canonical": None, "extraction": None,
                             "resolved": {}, "privacy": privacy, "redactions": [],
                             "deidentified_text": "", "processing_status": "excluded",
                             "extraction_status": "not_applicable", "failure_code": reason,
                             "page_count": excluded_pages, "ocr_page_count": excluded_ocr})
                continue
            canonical = store.load_artifact(checkpoint, "canonical", CanonicalDocument,
                                            _extraction_fingerprint(config, record))
            if canonical is None:
                privacy = PrivacyResult(application_id=record.application_id,
                                        document_id=record.document_id,
                                        release_status="withheld",
                                        reason_codes=["processing_failed"])
                rows.append({"document": record, "canonical": None, "extraction": None,
                             "resolved": {}, "privacy": privacy, "redactions": [],
                             "deidentified_text": "", "processing_status": "failed",
                             "extraction_status": "failed", "failure_code": checkpoint.failure_code,
                             "page_count": 0, "ocr_page_count": 0})
                continue
            page_count = len(canonical.pages)
            ocr_page_count = sum(page.extraction_method == "ocr" for page in canonical.pages)
            model_type = CVExtraction if record.document_type == DocumentType.CV else LetterExtraction
            semantic_fp = _semantic_fingerprint(config, canonical)
            extraction = store.load_artifact(checkpoint, "semantic", model_type, semantic_fp)
            if extraction is None:
                privacy = PrivacyResult(application_id=record.application_id,
                                        document_id=record.document_id,
                                        release_status="withheld",
                                        reason_codes=["processing_failed"])
                rows.append({"document": record, "canonical": None, "extraction": None,
                             "resolved": {}, "privacy": privacy, "redactions": [],
                             "deidentified_text": "", "processing_status": "failed",
                             "extraction_status": "failed", "failure_code": checkpoint.failure_code,
                             "page_count": page_count, "ocr_page_count": ocr_page_count})
                continue
            resolved_path = protected / "entity_mappings" / f"{record.document_id}.json"
            resolved = read_json(resolved_path) if resolved_path.exists() else registry.resolve_document(
                canonical, extraction)
            privacy_fp = _privacy_fingerprint(config, semantic_fp, resolved)
            artifact = store.load_artifact(checkpoint, "privacy", None, privacy_fp)
            if artifact is None:
                privacy = PrivacyResult(application_id=record.application_id,
                                        document_id=record.document_id,
                                        release_status="withheld",
                                        reason_codes=["privacy_not_completed"])
                artifact = {"privacy": privacy.model_dump(mode="json"), "redactions": [],
                            "deidentified_text": ""}
            rows.append({"document": record, "canonical": None, "extraction": extraction,
                         "resolved": resolved, "privacy": PrivacyResult.model_validate(artifact["privacy"]),
                         "redactions": artifact.get("redactions", []),
                         "deidentified_text": artifact.get("deidentified_text", ""),
                         "processing_status": "completed", "extraction_status": "completed",
                         "page_count": page_count, "ocr_page_count": ocr_page_count})
        return [row.model_dump(mode="json") for row in applications], rows
    finally:
        registry.close()


def export_candidate_stage(config: PipelineConfig) -> Path:
    applications, processed = load_processed(config)
    registry = EntityRegistry(config.state_root / "registry.sqlite")
    try:
        package = build_candidate(
            config.output_root, applications, processed, registry,
            application_metadata_csv=config.application_metadata_csv,
        )
        sample = select_review_sample(processed, config.privacy.review_fraction,
                                      config.privacy.review_minimum)
        review_path = config.output_root / "protected" / "review" / "sample.csv"
        write_csv(review_path,
                  ["document_id", "application_id", "document_type", "review_decision",
                   "reviewer_note"], sample, 0o600)
        atomic_json(config.output_root / "protected" / "review" / "sample_manifest.json", {
            "candidate_manifest_sha256": sha256_file(package / "manifest.json"),
            "document_ids": [row["document_id"] for row in sample],
        })
        return package
    finally:
        registry.close()


def apply_ner_review_stage(config: PipelineConfig, decisions: Path) -> dict[str, Any]:
    """Apply explicit document-level decisions to ambiguous NER findings only."""
    with decisions.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    allowed = {"preserve", "withhold"}
    parsed: dict[str, str] = {}
    for row in rows:
        document_id = str(row.get("document_id", "")).strip()
        decision = str(row.get("decision", "")).strip().casefold()
        if not document_id or decision not in allowed or document_id in parsed:
            raise ContractError("invalid_ner_review_decisions")
        parsed[document_id] = decision

    _, documents = load_inventory(config)
    records = {row.document_id: row for row in documents}
    store = CheckpointStore(config.output_root / "protected", config.cache_fingerprint())
    applied = {"preserve": 0, "withhold": 0}
    for document_id, decision in parsed.items():
        record = records.get(document_id)
        if record is None:
            raise ContractError("unknown_ner_review_document")
        checkpoint = store.load_metadata(record)
        artifact = store.load_artifact(checkpoint, "privacy")
        if not isinstance(artifact, dict):
            raise ContractError("ner_review_privacy_artifact_missing")
        privacy = PrivacyResult.model_validate(artifact["privacy"])
        if privacy.release_status != "review_required" or not any(
                row.disposition == "review_required" for row in privacy.findings):
            raise ContractError("ner_review_document_not_ambiguous")
        if decision == "preserve":
            privacy.release_status = "validated_candidate"
            privacy.reason_codes = ["human_ner_review_preserved"]
            privacy.findings = [row.model_copy(update={"disposition": "advisory"})
                                for row in privacy.findings]
            privacy.advisory_count += len(privacy.findings)
            privacy.content_sha256 = sha256_bytes(
                str(artifact.get("deidentified_text", "")).encode("utf-8"))
        else:
            privacy.release_status = "withheld"
            privacy.reason_codes = ["human_ner_review_withheld"]
            privacy.content_sha256 = None
        artifact["privacy"] = privacy.model_dump(mode="json")
        stage_fp = checkpoint.stage_fingerprints.get("privacy")
        if not stage_fp:
            raise ContractError("ner_review_privacy_fingerprint_missing")
        store.save_artifact(checkpoint, "privacy", artifact, stage_fp)
        atomic_json(config.output_root / "protected" / "qa_reports" /
                    f"{document_id}.json", privacy)
        applied[decision] += 1
    return {"decision_count": len(parsed), "applied": applied}


def finalize_review_stage(config: PipelineConfig, decisions: Path) -> dict[str, Any]:
    manifest_path = config.output_root / "protected" / "review" / "sample_manifest.json"
    if not manifest_path.exists():
        raise ContractError("review_sample_manifest_missing")
    manifest = read_json(manifest_path)
    candidate_manifest = config.output_root / "researcher_candidate" / "manifest.json"
    if not candidate_manifest.exists() or sha256_file(candidate_manifest) != manifest["candidate_manifest_sha256"]:
        raise ContractError("candidate_changed_after_review_sample")
    validate_candidate_package(config.output_root)
    approval = validate_review(decisions, set(manifest["document_ids"]))
    approval["candidate_manifest_sha256"] = manifest["candidate_manifest_sha256"]
    atomic_json(config.output_root / "protected" / "review" / "approval.json", approval)
    return approval


def release_stage(config: PipelineConfig) -> Path:
    approval_path = config.output_root / "protected" / "review" / "approval.json"
    if config.privacy.require_human_review and not approval_path.exists():
        raise ContractError("human_review_approval_missing")
    approval = read_json(approval_path) if approval_path.exists() else {"reviewed_document_count": 0}
    validate_candidate_package(config.output_root)
    return release_candidate(config.output_root, approval)


def status_stage(config: PipelineConfig) -> dict[str, Any]:
    summary_path = config.output_root / "metrics" / "run_summary.json"
    if summary_path.exists():
        return read_json(summary_path)
    inventory_path = config.output_root / "protected" / "inventory.json"
    if inventory_path.exists():
        inventory = read_json(inventory_path)
        return {"status": "inventoried", "application_count": len(inventory.get("applications", [])),
                "document_count": len(inventory.get("documents", []))}
    return {"status": "not_started"}
