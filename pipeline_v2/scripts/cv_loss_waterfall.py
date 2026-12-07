#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a protected, value-free CV loss waterfall")
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    protected = args.run_root / "protected"
    inventory = read(protected / "inventory.json")
    documents = inventory.get("documents", [])
    rows: list[dict] = []
    for document in documents:
        if document.get("document_type") != "cv":
            continue
        document_id = document["document_id"]
        checkpoint_path = protected / "checkpoints" / document_id / "checkpoint.json"
        extraction_path = protected / "extraction_results" / f"{document_id}.json"
        ledger_path = protected / "candidate_ledgers" / f"{document_id}.json"
        checkpoint = read(checkpoint_path) if checkpoint_path.exists() else {}
        extraction = read(extraction_path) if extraction_path.exists() else {}
        ledger = read(ledger_path).get("candidates", []) if ledger_path.exists() else []
        section_rows = {}
        for name in ("education", "employment", "publications"):
            section = extraction.get(name, {})
            candidates = [row for row in ledger if row.get("section") == name]
            section_rows[name] = {
                "status": section.get("status", "not_processed"),
                "item_count": len(section.get("items", [])),
                "validation_flags": section.get("validation_flags", []),
                "candidate_count": len(candidates),
                "candidate_dispositions": dict(Counter(
                    str(row.get("disposition", "missing")) for row in candidates)),
            }
        rows.append({
            "application_id": document.get("application_id"),
            "document_id": document_id,
            "classification_status": document.get("classification_status"),
            "canonical_status": checkpoint.get("stages", {}).get("canonical", "missing"),
            "semantic_status": checkpoint.get("stages", {}).get("semantic", "missing"),
            "privacy_status": checkpoint.get("stages", {}).get("privacy", "missing"),
            "failure_stage": checkpoint.get("failure_stage"),
            "failure_code": checkpoint.get("failure_code"),
            "sections": section_rows,
        })
    aggregate = {
        "cv_count": len(rows),
        "canonical_status": dict(Counter(row["canonical_status"] for row in rows)),
        "semantic_status": dict(Counter(row["semantic_status"] for row in rows)),
        "privacy_status": dict(Counter(row["privacy_status"] for row in rows)),
        "failure_codes": dict(Counter(str(row["failure_code"]) for row in rows
                                      if row["failure_code"])),
        "section_status": {
            name: dict(Counter(row["sections"][name]["status"] for row in rows))
            for name in ("education", "employment", "publications")
        },
        "section_items": {
            name: sum(row["sections"][name]["item_count"] for row in rows)
            for name in ("education", "employment", "publications")
        },
        "candidate_dispositions": dict(Counter(
            disposition
            for row in rows
            for section in row["sections"].values()
            for disposition, count in section["candidate_dispositions"].items()
            for _ in range(count)
        )),
    }
    output = args.output or protected / "qa_reports" / "cv_loss_waterfall.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps({"schema_version": "2.2", "aggregate": aggregate,
                                     "documents": rows}, indent=2) + "\n", encoding="utf-8")
    os.chmod(temporary, 0o600)
    temporary.replace(output)
    print(json.dumps(aggregate, indent=2))
    print(f"Protected report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
