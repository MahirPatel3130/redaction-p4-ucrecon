from __future__ import annotations

import re
from dataclasses import dataclass

from .util import stable_id


HEADING_PATTERNS = {
    "education": re.compile(
        r"(?i)^\s*(education|academic background|academic training|degrees?|qualifications?)\s*:?[ \t]*$"),
    "employment": re.compile(
        r"(?i)^\s*(employment|professional experience|academic (appointments?|positions?)|"
        r"appointments?|positions?|experience|career history|professional appointments?)\s*:?[ \t]*$"),
    "publications": re.compile(
        r"(?i)^\s*(selected )?(publications?|published (papers?|work)|articles?|research papers?|"
        r"working papers?|works? in progress|work in progress|forthcoming|accepted|under review|"
        r"books? and chapters?|book chapters?|conference papers?|manuscripts?)\s*:?[ \t]*$"),
    "research": re.compile(
        r"(?i)^\s*(research( interests?| fields?| methods?| agenda)?|fields? and methods?)\s*:?[ \t]*$"),
}

YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
DOI = re.compile(r"(?i)\b10\.\d{4,9}/\S+")
LIST_START = re.compile(r"^\s*(?:[-*•▪◦]|\(?\d+[.)]|\[\d+\])\s+")
DEGREE = re.compile(
    r"(?i)\b(?:ph\.?d\.?|d\.?phil\.?|doctor(?:ate|al)?|m\.?a\.?|m\.?s\.?|m\.?sc\.?|"
    r"master(?:'s)?|b\.?a\.?|b\.?s\.?|b\.?sc\.?|bachelor(?:'s)?|degree|diploma)\b")
ROLE = re.compile(
    r"(?i)\b(?:professor|lecturer|instructor|research(?:er| fellow| assistant)?|economist|"
    r"scientist|director|manager|analyst|consultant|postdoc(?:toral)?|fellow|assistant|associate|"
    r"chair|faculty|intern|employment|appointment)\b")


@dataclass(frozen=True)
class CVCandidate:
    candidate_id: str
    section: str
    start: int
    end: int
    boundary_quality: str
    signals: tuple[str, ...]

    def public_record(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "section": self.section,
            "start": self.start,
            "end": self.end,
            "boundary_quality": self.boundary_quality,
            "signals": list(self.signals),
            "disposition": "pending",
        }


def _lines(text: str) -> list[tuple[int, int, str]]:
    result: list[tuple[int, int, str]] = []
    cursor = 0
    for line in text.splitlines(keepends=True):
        result.append((cursor, cursor + len(line), line))
        cursor += len(line)
    if cursor < len(text):
        result.append((cursor, len(text), text[cursor:]))
    return result


def _generic_heading(value: str) -> bool:
    stripped = value.strip()
    return bool(
        stripped
        and len(stripped) <= 90
        and re.fullmatch(r"[A-Z0-9 &/(),.\-]+", stripped)
        and any(character.isalpha() for character in stripped)
    )


def section_regions(text: str) -> list[tuple[str, int, int]]:
    lines = _lines(text)
    headings: list[tuple[int, str | None]] = []
    for index, (_, _, line) in enumerate(lines):
        stripped = line.strip()
        section = next((name for name, pattern in HEADING_PATTERNS.items()
                        if pattern.match(stripped)), None)
        if section or _generic_heading(stripped):
            headings.append((index, section))
    regions: list[tuple[str, int, int]] = []
    for position, (index, section) in enumerate(headings):
        if section is None:
            continue
        end_index = headings[position + 1][0] if position + 1 < len(headings) else len(lines)
        start = lines[index][1]
        end = lines[end_index][0] if end_index < len(lines) else len(text)
        if start < end and text[start:end].strip():
            regions.append((section, start, end))
    return regions


def _signals(section: str, value: str) -> tuple[str, ...]:
    rows: list[str] = []
    if LIST_START.match(value):
        rows.append("list_marker")
    if YEAR.search(value):
        rows.append("year")
    if DOI.search(value):
        rows.append("doi")
    if section == "education" and DEGREE.search(value):
        rows.append("degree")
    if section == "employment" and ROLE.search(value):
        rows.append("role")
    return tuple(rows)


def _candidate_starts(section: str, region_lines: list[tuple[int, int, str]]) -> list[int]:
    starts: list[int] = []
    previous_blank = True
    for index, (_, _, line) in enumerate(region_lines):
        stripped = line.strip()
        if not stripped:
            previous_blank = True
            continue
        signals = _signals(section, line)
        strong = "list_marker" in signals or "doi" in signals
        if section == "education":
            strong = strong or "degree" in signals
        elif section == "employment":
            strong = strong or ("role" in signals and "year" in signals)
        elif section == "publications":
            strong = strong or ("year" in signals and len(stripped) >= 20)
        if not starts or strong or previous_blank:
            starts.append(index)
        previous_blank = False
    return starts


def _region_candidates(document_id: str, section: str, start: int, end: int,
                       text: str) -> list[CVCandidate]:
    region_lines = [row for row in _lines(text) if row[1] > start and row[0] < end]
    starts = _candidate_starts(section, region_lines)
    result: list[CVCandidate] = []
    for position, line_index in enumerate(starts):
        candidate_start = max(start, region_lines[line_index][0])
        next_index = starts[position + 1] if position + 1 < len(starts) else len(region_lines)
        candidate_end = min(end, region_lines[next_index][0] if next_index < len(region_lines)
                            else region_lines[-1][1])
        while candidate_end > candidate_start and text[candidate_end - 1].isspace():
            candidate_end -= 1
        if candidate_start >= candidate_end:
            continue
        value = text[candidate_start:candidate_end]
        signals = _signals(section, value)
        quality = "strong" if signals else "uncertain"
        result.append(CVCandidate(
            candidate_id=stable_id(
                "cvcandidate", f"{document_id}:{section}:{candidate_start}:{candidate_end}"),
            section=section, start=candidate_start, end=candidate_end,
            boundary_quality=quality, signals=signals,
        ))
    return result


def generate_cv_candidates(document_id: str, text: str) -> list[CVCandidate]:
    """Generate a high-recall, source-grounded ledger without interpreting fields."""
    regions = section_regions(text)
    result: list[CVCandidate] = []
    for section, start, end in regions:
        if section != "research":
            result.extend(_region_candidates(document_id, section, start, end, text))

    # Heading-free CVs still receive candidates from strong line-level evidence. Limit this
    # fallback to sections not already represented so ordinary CVs are not double-counted.
    represented = {row.section for row in result}
    lines = _lines(text)
    for section, pattern in (("education", DEGREE), ("employment", ROLE)):
        if section in represented:
            continue
        for start, end, line in lines:
            if pattern.search(line) and (YEAR.search(line) or LIST_START.match(line)):
                result.extend(_region_candidates(document_id, section, start, end, text))
    if "publications" not in represented:
        for start, end, line in lines:
            if DOI.search(line) or (LIST_START.match(line) and YEAR.search(line)):
                result.extend(_region_candidates(document_id, "publications", start, end, text))

    unique: dict[tuple[str, int, int], CVCandidate] = {}
    for row in result:
        unique[(row.section, row.start, row.end)] = row
    return sorted(unique.values(), key=lambda row: (row.start, row.end, row.section))


def batch_candidates(candidates: list[CVCandidate], text: str, maximum_entries: int,
                     maximum_characters: int) -> list[tuple[int, str, tuple[str, ...]]]:
    batches: list[tuple[int, str, tuple[str, ...]]] = []
    current: list[CVCandidate] = []
    for candidate in candidates:
        projected_start = current[0].start if current else candidate.start
        projected_end = candidate.end
        if current and (len(current) >= maximum_entries
                        or projected_end - projected_start > maximum_characters):
            start, end = current[0].start, current[-1].end
            batches.append((start, text[start:end], tuple(row.candidate_id for row in current)))
            current = []
        current.append(candidate)
    if current:
        start, end = current[0].start, current[-1].end
        batches.append((start, text[start:end], tuple(row.candidate_id for row in current)))
    return batches
