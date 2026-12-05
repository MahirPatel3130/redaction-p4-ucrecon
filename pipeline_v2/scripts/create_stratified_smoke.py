#!/usr/bin/env python3
"""Create a deterministic symlink-only smoke corpus without copying P4 PDFs."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


CV = re.compile(r"(?:^|[^a-z])(?:cv|curriculum[ _-]?vitae)(?:[^a-z]|$)", re.I)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--input-root", action="append", type=Path, required=True)
    result.add_argument("--output-root", type=Path, required=True)
    result.add_argument("--count", type=int, default=40)
    result.add_argument("--previous-run", type=Path)
    return result


def previous_failure_paths(run: Path | None) -> set[str]:
    if run is None:
        return set()
    inventory = run / "protected" / "inventory.json"
    checkpoints = run / "protected" / "checkpoints"
    if not inventory.is_file():
        return set()
    payload = json.loads(inventory.read_text(encoding="utf-8"))
    applications = {row["application_id"]: row["source_application_path"]
                    for row in payload.get("applications", [])}
    result: set[str] = set()
    for row in payload.get("documents", []):
        checkpoint = checkpoints / row["document_id"] / "checkpoint.json"
        if checkpoint.is_file():
            state = json.loads(checkpoint.read_text(encoding="utf-8"))
            if state.get("failure_stage"):
                result.add(str(applications.get(row["application_id"], "")))
    return result


def main() -> int:
    args = parser().parse_args()
    if args.output_root.exists() and any(args.output_root.iterdir()):
        raise SystemExit("output_root_must_be_empty")
    failed = previous_failure_paths(args.previous_run)
    strata: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    for root in args.input_root:
        for application in sorted(path for path in root.iterdir() if path.is_dir()):
            pdfs = sorted(path for path in application.iterdir()
                          if path.is_file() and path.suffix.casefold() == ".pdf")
            cvs = [path for path in pdfs if CV.search(path.stem)]
            relative = application.relative_to(root).as_posix()
            key = "normal"
            if relative in failed:
                key = "previous_failure"
            elif not cvs:
                key = "missing_filename_cv"
            elif len(cvs) > 1:
                key = "multiple_filename_cv"
            elif len(pdfs) != 4:
                key = "irregular_pdf_count"
            elif any(path.stat().st_size > 2_000_000 for path in pdfs):
                key = "large_document"
            strata[key].append((root, application))
    selected: list[tuple[Path, Path]] = []
    order = ("previous_failure", "missing_filename_cv", "multiple_filename_cv",
             "irregular_pdf_count", "large_document", "normal")
    while len(selected) < args.count:
        changed = False
        for key in order:
            if strata[key] and len(selected) < args.count:
                selected.append(strata[key].pop(0))
                changed = True
        if not changed:
            break
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest = []
    for root, application in selected:
        target_root = args.output_root / root.name
        target_root.mkdir(exist_ok=True)
        target = target_root / application.name
        target.symlink_to(application.resolve(), target_is_directory=True)
        manifest.append({"input_root": root.name, "application": application.name})
    (args.output_root / "selection.json").write_text(
        json.dumps({"count": len(manifest), "applications": manifest}, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({"selected": len(manifest), "output_root": str(args.output_root)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
