"""Discover and validate local supervised fine-tuning datasets."""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

from training.audit import PINNED_SHA256, normalize

MAX_BYTES = 32 * 1024 * 1024
MAX_ROWS = 5000
T01_REPO = "itsalloverig/mike-dataset"


@dataclass(frozen=True)
class Example:
    prompt: str
    answer: str
    group: str


def practice_examples() -> list[Example]:
    clauses = {
        "delivery": "Return the equipment to Lake Depot within {days} days of the delivery date.",
        "notice": "Send written notice to the project coordinator at least {days} days before the planned closure.",
        "rental": "Pay the rental invoice within {days} days after receiving it.",
        "records": "Keep the inspection log for {days} days after each inspection.",
        "repair": "Report repair requests through the service desk within {days} days of discovering the issue.",
        "inventory": "Complete the inventory count within {days} days after the warehouse reopens.",
        "handover": "Submit the handover checklist within {days} days after the final walkthrough.",
        "refund": "Process any approved refund within {days} days after sending the approval notice.",
    }
    return [
        Example(
            f"Answer using only this fictional agreement.\n\nClause: {clause.format(days=days)}\n\n{question}",
            f"The clause specifies **{days} days**.", group,
        )
        for group, clause in clauses.items()
        for days, question in zip((5, 12, 24, 45), (
            "What time limit does the clause give?", "How many days does the clause allow?",
            "State the deadline in days.", "What period is specified?",
        ))
    ]


def load_examples(path: Path) -> tuple[list[Example], str]:
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Choose a JSONL dataset of at most 32 MiB.")
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest == PINNED_SHA256:
        raise ValueError("MIKE (T01) is on audit hold and has zero approved training rows.")
    examples = {}
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if line_number > MAX_ROWS:
                raise ValueError("Choose a dataset with at most 5,000 lines.")
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"Line {line_number} is not valid JSON.") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Line {line_number} must be a JSON object.")
            prompt = row.get("prompt", row.get("instruction", row.get("question")))
            answer = row.get("completion", row.get("response", row.get("output", row.get("answer"))))
            extra = row.get("input", "")
            source = row.get("source", "")
            if not all(isinstance(item, str) for item in (prompt, answer, extra, source)) or not prompt.strip() or not answer.strip():
                raise ValueError(f"Line {line_number} needs a text prompt and answer.")
            prompt = "\n\n".join(item.strip() for item in (prompt, extra, source) if item.strip())
            answer = answer.strip()
            key = normalize(prompt)
            if key in examples:
                if normalize(examples[key].answer) != normalize(answer):
                    raise ValueError(f"Line {line_number} has a conflicting answer for a repeated prompt.")
                continue
            group = row.get("group_id") or row.get("source_url") or key
            if not isinstance(group, str):
                raise ValueError(f"Line {line_number} needs a text group identifier.")
            examples[key] = Example(prompt, answer, normalize(group))
    rows = list(examples.values())
    split_examples(rows)
    return rows, digest


def split_examples(rows: list[Example]) -> tuple[list[Example], list[Example]]:
    groups = sorted({row.group for row in rows})
    if len(groups) < 5:
        raise ValueError("Use at least five distinct prompts or dataset groups for a separate evaluation split.")
    random.Random(42).shuffle(groups)
    validation = set(groups[: max(1, len(groups) // 5)])
    return ([row for row in rows if row.group not in validation], [row for row in rows if row.group in validation])
