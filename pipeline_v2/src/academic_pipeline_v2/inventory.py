from __future__ import annotations

import re
from pathlib import Path

from .config import PipelineConfig
from .errors import ExtractionError
from .models import ApplicationRecord, DocumentRecord, DocumentType
from .util import sha256_file, stable_id


CV_PATTERN = re.compile(r"(?:^|[^a-z])(?:cv|curriculum[ _-]?vitae)(?:[^a-z]|$)", re.IGNORECASE)
LETTER_PATTERN = re.compile(
    r"(?:^|[^a-z])(?:recommend(?:ation)?|reference|ref(?:erence)?[ _-]?letter|lor|letter)"
    r"(?:[^a-z]|$)", re.IGNORECASE,
)


def build_inventory(config: PipelineConfig) -> tuple[list[ApplicationRecord], list[DocumentRecord]]:
    applications: list[ApplicationRecord] = []
    documents: list[DocumentRecord] = []
    seen_applications: set[str] = set()
    seen_documents: set[str] = set()
    root_names = [root.name.casefold() for root in config.input_roots]
    if len(root_names) != len(set(root_names)):
        raise ExtractionError("duplicate_input_root_names_require_unique_names")
    for root in config.input_roots:
        if not root.is_dir():
            raise ExtractionError("input_root_missing")
        root_namespace = f"{config.namespace}:{root.name}"
        for application_dir in sorted(
            (path for path in root.iterdir() if path.is_dir() and not path.name.startswith(".")),
            key=lambda path: path.name.casefold(),
        ):
            relative_app = application_dir.relative_to(root).as_posix()
            app_id = stable_id("application", f"{root_namespace}/{relative_app}")
            if app_id in seen_applications:
                raise ExtractionError("application_id_collision")
            seen_applications.add(app_id)
            pdfs = sorted(
                (path for path in application_dir.iterdir()
                 if path.is_file() and path.suffix.casefold() == ".pdf"),
                key=lambda path: path.name.casefold(),
            )
            cvs = [path for path in pdfs if CV_PATTERN.search(path.stem)]
            flags: list[str] = []
            if not cvs:
                flags.append("no_filename_cv_candidate")
            elif len(cvs) > 1:
                flags.append("multiple_filename_cv_candidates")
            selected: list[tuple[Path, DocumentType, int | None]] = []
            letter_index = 0
            for path in pdfs:
                if CV_PATTERN.search(path.stem):
                    selected.append((path, DocumentType.CV, None))
                elif LETTER_PATTERN.search(path.stem):
                    letter_index += 1
                    selected.append((path, DocumentType.LETTER, letter_index))
                else:
                    selected.append((path, DocumentType.UNCLASSIFIED, None))
            document_ids: list[str] = []
            hashes: dict[str, str] = {}
            for path, document_type, letter_index in selected:
                relative_document = f"{relative_app}/{path.name}"
                doc_id = stable_id("document", f"{root_namespace}/{relative_document}")
                if doc_id in seen_documents:
                    raise ExtractionError("document_id_collision")
                seen_documents.add(doc_id)
                document_ids.append(doc_id)
                source_hash = sha256_file(path)
                duplicate_of = hashes.get(source_hash)
                if duplicate_of is None:
                    hashes[source_hash] = doc_id
                source = "filename" if document_type != DocumentType.UNCLASSIFIED else "none"
                documents.append(DocumentRecord(
                    application_id=app_id,
                    document_id=doc_id,
                    document_type=document_type,
                    letter_index=letter_index,
                    source_path=str(path.resolve()),
                    source_relative_path=relative_document,
                    source_sha256=source_hash,
                    inventory_flags=list(flags),
                    classification_confidence=(0.99 if source == "filename" else None),
                    classification_source=("duplicate" if duplicate_of else source),
                    classification_status=("classified" if source == "filename" else "unclassified"),
                    classification_reason_code=("filename_candidate" if source == "filename"
                                                else None),
                    duplicate_of_document_id=duplicate_of,
                ))
            applications.append(ApplicationRecord(
                application_id=app_id,
                source_root_namespace=root_namespace,
                source_application_path=relative_app,
                status="inventory_flagged" if flags else "inventoried",
                inventory_flags=flags,
                document_ids=document_ids,
            ))
    return applications, documents
