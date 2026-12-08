#!/usr/bin/env python3
"""Create the immutable final-production V2 configuration."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--previous-run", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--state-root", type=Path, required=True)
    parser.add_argument("--application-metadata-csv", type=Path)
    args = parser.parse_args()

    roots = sorted(
        path.resolve() for path in args.data_root.iterdir()
        if path.is_dir() and path.name.startswith("recruitment_")
    )
    if not roots:
        raise SystemExit("no_source_recruitment_roots_found")

    payload = yaml.safe_load(args.template.read_text(encoding="utf-8"))
    payload["input_roots"] = [str(path) for path in roots]
    payload["output_root"] = str(args.run_root)
    payload["state_root"] = str(args.state_root)
    payload["namespace"] = "ucr_economics_final_v2_production"
    payload["reuse_canonical_from"] = str(args.previous_run)
    payload["reuse_semantic_from"] = str(args.previous_run)
    payload["application_metadata_csv"] = (
        str(args.application_metadata_csv.resolve())
        if args.application_metadata_csv else None
    )
    payload["privacy"]["require_human_review"] = False
    args.config.parent.mkdir(parents=True, exist_ok=True)
    args.config.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    print(f"Configuration created: {args.config}")
    print(f"Recruitment roots: {len(roots)}")
    for root in roots:
        print(f"- {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
