"""Audit the pinned T01 training dataset without exporting individual records."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

PINNED_REVISION = "6a54ecb9fc05a4daf5c3289bdb0b4602f738fd0c"
PINNED_SHA256 = "0b0d9f73a2d503083d27747fdde37dd930ba0dda803066fbf182da3cb3016918"
REQUIRED_TEXT_FIELDS = ("instruction", "input", "source", "response", "task_type", "group_id")
PUBLISHER_FIELDS = ("task_type", "legal_area", "original_provenance", "provenance_status", "license_status", "original_license")
CITATION = re.compile(r"\b(?:section|article|rule)\s+\d+[a-z]?\b", re.I)
CONTACT_PATTERNS = {
    "email_like": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
    "india_mobile_like": re.compile(r"(?<!\w)(?:\+91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\w)"),
    "pan_like": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "aadhaar_format_like": re.compile(r"(?<!\d)[2-9]\d{3}[ -]\d{4}[ -]\d{4}(?!\d)"),
}
OFFICIAL_HOSTS = {"indiacode.gov.in", "www.indiacode.nic.in", "pib.gov.in", "www.pib.gov.in"}


def normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def audit(path: Path) -> dict:
    with path.open("rb") as raw:
        digest = hashlib.file_digest(raw, "sha256").hexdigest()
    if digest != PINNED_SHA256:
        raise ValueError("The input does not match the audited T01 artifact.")
    categories = {field: Counter() for field in PUBLISHER_FIELDS}
    totals = Counter()
    contacts = Counter()
    touchpoints = Counter()
    groups = set()
    triplets = set()
    declared_response = set()
    by_prompt = defaultdict(set)
    by_prompt_groups = defaultdict(set)
    with path.open(encoding="utf-8") as data:
        for number, line in enumerate(data, 1):
            row = json.loads(line)
            if not all(isinstance(row.get(field), str) for field in REQUIRED_TEXT_FIELDS):
                raise ValueError(f"Unexpected T01 record schema at line {number}")
            totals["rows"] += 1
            for field, counts in categories.items():
                counts[row.get(field) or "(empty)"] += 1
            groups.add(row["group_id"])
            totals["invalid_group_id"] += not bool(re.fullmatch("[a-f0-9]{64}", row["group_id"]))
            instruction, scenario, source, response = map(normalize, (
                row["instruction"], row["input"], row["source"], row["response"],
            ))
            totals["blank_core_text"] += not instruction or not response
            prompt = (instruction, scenario, source)
            triplet = (*prompt, response)
            totals["exact_normalized_duplicate_rows"] += triplet in triplets
            triplets.add(triplet)
            by_prompt[prompt].add(response)
            by_prompt_groups[prompt].add(row["group_id"])

            raw_url = row.get("source_url") or ""
            official = urlsplit(raw_url).hostname in OFFICIAL_HOSTS if raw_url else False
            totals["rows_with_source_text"] += bool(source)
            totals["rows_with_source_url"] += bool(raw_url)
            totals["rows_with_official_source_url"] += official
            totals["marked_citation_required"] += row.get("citation_required") is True
            totals["citation_required_without_official_url"] += row.get("citation_required") is True and not official
            totals["numbered_citation_in_response"] += bool(CITATION.search(row["response"]))
            totals["numbered_citation_without_official_url"] += not official and bool(CITATION.search(row["response"]))
            if official:
                touchpoints[raw_url] += 1
                declared_response.add(response)
            text = "\n".join(row[field] for field in ("instruction", "input", "source", "response"))
            flagged = {key for key, pattern in CONTACT_PATTERNS.items() if pattern.search(text)}
            contacts.update(flagged)
            totals["rows_with_contact_pattern"] += bool(flagged)
    totals["declared_groups"] = len(groups)
    totals["distinct_normalized_prompts"] = len(by_prompt)
    totals["prompts_with_multiple_responses"] = sum(len(answers) > 1 for answers in by_prompt.values())
    totals["prompts_across_declared_groups"] = sum(len(group_ids) > 1 for group_ids in by_prompt_groups.values())
    totals["distinct_official_url_responses"] = len(declared_response)

    return {
        "dataset": "MIKE High-Signal Indian Legal Triage Dataset",
        "inventory_id": "T01",
        "revision": PINNED_REVISION,
        "sha256": digest,
        "size_bytes": path.stat().st_size,
        "publisher_license": "CC BY 4.0",
        "attribution": "MIKE High-Signal Indian Legal Triage Dataset, itsalloverig, 2026",
        "decision": "Hold for factual fine-tuning",
        "approved_training_rows": 0,
        "counts": totals,
        "publisher_declared_labels": categories,
        "contact_pattern_counts": contacts,
        "official_source_urls": touchpoints,
        "limitations": [
            "The audit checks the pinned file, structure, metadata, duplicate and conflicting responses, and contact-like patterns. It does not certify ownership, legal accuracy, or absence of personal data.",
            "The publisher describes synthetic or user-owned examples and official-source paraphrases. A source URL does not establish that every claim in the response is supported.",
            "The source-linked rows cover three criminal-transition provisions and reuse a small number of completions. They cannot provide a broad, independent held-out evaluation.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = json.dumps(audit(args.input), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
