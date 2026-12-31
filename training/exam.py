"""A short reading exam, so a training run reports whether the model got better or worse.

Loss only shows that a model fits its examples. A model can lower its loss and still start
reading clauses backwards. The exam asks yes-or-no questions about clauses that never appear
in training. Half the answers are "yes", so always giving the same answer scores 50%.
"""
from __future__ import annotations

import re

from training.audit import normalize

CLAUSES = (
    ("No pets are allowed in the flat.", "Can the tenant keep a dog in the flat?", "no"),
    ("The tenant may sublet a room with the owner's written consent.", "Can the tenant sublet a room if the owner agrees in writing?", "yes"),
    ("The deposit is not refundable if the tenant leaves before six months.", "Does a tenant who leaves after two months get the deposit back?", "no"),
    ("The company shall pay overtime for work beyond eight hours a day.", "Is a worker who works ten hours in a day owed overtime?", "yes"),
    ("The buyer may return the goods within ten days of delivery.", "Can the buyer return the goods on the fifth day after delivery?", "yes"),
    ("The buyer may return the goods within ten days of delivery.", "Can the buyer return the goods on the thirtieth day after delivery?", "no"),
    ("Neither party may end this agreement during the first year.", "Can a party end the agreement in the third month?", "no"),
    ("Either party may end this agreement by giving thirty days' written notice.", "Can one party end the agreement by giving thirty days' written notice?", "yes"),
    ("The contractor is not liable for delay caused by floods.", "Is the contractor liable if a flood delays the work?", "no"),
    ("The lender may charge interest on any late payment.", "Can the lender charge interest if a payment is late?", "yes"),
    ("Visitors must leave the premises before 10 pm.", "May a visitor stay on the premises until midnight?", "no"),
    ("The insurer shall cover damage caused by fire.", "Does the insurer cover damage caused by fire?", "yes"),
)
HELD_OUT_LIMIT = 12
PASS_MARK = 10  # guessing reaches 10 of 12 about once in 50 tries


def question(clause: str, asked: str) -> str:
    return f"Answer using only this clause. Begin with yes or no.\n\nClause: {clause}\n\n{asked}"


def reads_right(answer: str, expected: str) -> bool:
    match = re.search(r"\b(yes|no)\b", answer.casefold())
    return bool(match) and match[1] == expected


def overlap(answer: str, reference: str) -> float:
    """Word overlap (F1) between an answer and the held-out reference."""
    given, wanted = (re.findall(r"\w+", normalize(text)) for text in (answer, reference))
    shared = sum(min(given.count(word), wanted.count(word)) for word in set(given))
    return 2 * shared / (len(given) + len(wanted)) if shared else 0.0


def sit(generate, held_out) -> dict:
    """Run the exam. `generate` maps a prompt to the model's answer."""
    held_out = held_out[:HELD_OUT_LIMIT]
    return {
        "reading": sum(reads_right(generate(question(clause, asked)), expected) for clause, asked, expected in CLAUSES),
        "reading_total": len(CLAUSES),
        "held_out": round(sum(overlap(generate(row.prompt), row.answer) for row in held_out) / len(held_out), 3),
    }


def verdict(before: dict, after: dict) -> str:
    """"worse" when it reads clauses less well, "guessing" when it cannot read them reliably at all,
    and "better" when it passes the exam and learned the task."""
    if after["reading"] < before["reading"]:
        return "worse"
    if after["reading"] < PASS_MARK:
        return "guessing"
    return "better" if after["held_out"] > before["held_out"] + 0.02 else "unchanged"
