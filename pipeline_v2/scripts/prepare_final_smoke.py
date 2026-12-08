#!/usr/bin/env python3
"""Prepare the final V2 smoke corpus and configuration safely."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--previous-run", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--smoke-input", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--state-root", type=Path, required=True)
    parser.add_argument("--application-metadata-csv", type=Path)
    parser.add_argument("--count", type=int, default=40)
    return parser.parse_args()


def move_incomplete(path: Path) -> None:
    candidate = path.with_name(f"{path.name}_incomplete")
    number = 1
    while candidate.exists():
        candidate = path.with_name(f"{path.name}_incomplete_{number}")
        number += 1
    path.rename(candidate)
    print(f"Moved incomplete smoke input to: {candidate}")


def main() -> int:
    args = parse_args()
    selection = args.smoke_input / "selection.json"
    if selection.is_file():
        payload = json.loads(selection.read_text(encoding="utf-8"))
        selected = payload.get("applications", [])
        malformed = any(
            str(row.get("application", "")).startswith("recruitment_")
            for row in selected
        )
        if malformed:
            move_incomplete(args.smoke_input)
            selection = args.smoke_input / "selection.json"
    if args.smoke_input.exists() and not selection.is_file():
        move_incomplete(args.smoke_input)
    if not selection.is_file():
        helper = Path(__file__).with_name("create_stratified_smoke.py")
        recruitment_roots = sorted(
            path for path in args.data_root.iterdir()
            if path.is_dir() and path.name.startswith("recruitment_")
        )
        if not recruitment_roots:
            raise SystemExit("no_source_recruitment_roots_found")
        command = ["python", str(helper)]
        for root in recruitment_roots:
            command.extend(["--input-root", str(root)])
        command.extend(
            [
                "--output-root", str(args.smoke_input),
                "--count", str(args.count),
                "--previous-run", str(args.previous_run),
            ]
        )
        subprocess.run(
            command,
            check=True,
        )

    recruitment_roots = sorted(
        path.resolve() for path in args.smoke_input.iterdir()
        if path.is_dir() and path.name.startswith("recruitment_")
    )
    if not recruitment_roots:
        raise SystemExit("no_smoke_recruitment_roots_found")

    config = yaml.safe_load(args.template.read_text(encoding="utf-8"))
    config["input_roots"] = [str(path) for path in recruitment_roots]
    config["output_root"] = str(args.run_root)
    config["state_root"] = str(args.state_root)
    # Preserve the production namespace so stable application/document IDs match the
    # checksum-verified artifacts being reused. The output/state roots still isolate the run.
    previous_inventory = args.previous_run / "protected" / "inventory.json"
    namespace = "ucr_economics_final_v2_production"
    if previous_inventory.is_file():
        previous_payload = json.loads(previous_inventory.read_text(encoding="utf-8"))
        previous_applications = previous_payload.get("applications", [])
        if previous_applications:
            source_namespace = str(previous_applications[0].get("source_root_namespace", ""))
            root_name = Path(str(config["input_roots"][0])).name
            suffix = f":{root_name}"
            if source_namespace.endswith(suffix):
                namespace = source_namespace[:-len(suffix)]
    config["namespace"] = namespace
    config["reuse_canonical_from"] = str(args.previous_run)
    config["reuse_semantic_from"] = str(args.previous_run)
    config["application_metadata_csv"] = (
        str(args.application_metadata_csv.resolve())
        if args.application_metadata_csv else None
    )
    config["privacy"]["require_human_review"] = False
    args.config.parent.mkdir(parents=True, exist_ok=True)
    args.config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(f"Configuration created: {args.config}")
    print(f"Recruitment roots: {len(recruitment_roots)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
