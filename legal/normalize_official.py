"""Build a local, provision-level corpus from the nine acquired official PDFs."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import re
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import pypdfium2.raw as pdfium

from core.config import ROOT, workspace_dir
from documents.pdf import open_pdf

HEADING = re.compile(r"^\*?\s*\[?\s*(?P<number>\d{1,3}[A-Z]{0,3})\s*\.(?:\s*\S.*)?$")
IPC_GOVERNMENT = re.compile(r"^\[17\s+[“\"]Government[”\"]\.", re.I)
STATE_NOTE = re.compile(r"^STATE AMENDMENTS?\b", re.I)
END_MATTER = re.compile(r"^(?:THE\s+)?(?:(?:FIRST|SECOND|THIRD)\s+)?SCHEDULE\b", re.I)
FRONT_HEADER = re.compile(r"^\s*(?:ARTICLES|SECTIONS)\s+", re.I)
CONSTITUTION_HEADER = re.compile(r"^(?:\d+\s+)?THE CONSTITUTION OF INDIA(?:\s+\d+)?$")


@dataclass(frozen=True)
class Publication:
    title: str
    document: str
    first_page: int
    last_provision: int
    last_page: int
    status: str = "in_force"
    starts: str | None = None


PUBLICATIONS = {
    "L01": Publication("Constitution of India", "CONSTITUTION", 33, 395, 283),
    "L02": Publication("Bharatiya Nyaya Sanhita, 2023", "BNS", 16, 358, 110, starts="2024-07-01"),
    "L03": Publication("Bharatiya Nagarik Suraksha Sanhita, 2023", "BNSS", 18, 531, 175, starts="2024-07-01"),
    "L04": Publication("Bharatiya Sakshya Adhiniyam, 2023", "BSA", 10, 170, 51, starts="2024-07-01"),
    "L05": Publication("Indian Penal Code, 1860", "IPC", 14, 511, 119, status="historical"),
    "L06": Publication("Code of Criminal Procedure, 1973", "CRPC", 21, 484, 196, status="historical"),
    "L07": Publication("Indian Evidence Act, 1872", "IEA", 9, 167, 60, status="historical"),
    "L08": Publication("Indian Contract Act, 1872", "ICA", 10, 266, 53),
    "L09": Publication("Consumer Protection Act, 2019", "CPA", 6, 107, 42),
}


def page_lines(page, minimum_size: float | None = None) -> list[tuple[str, bool]]:
    """Recover visual lines and detect bold provision headings."""
    with closing(page.get_textpage()) as textpage:
        glyphs = []
        fonts = Counter()
        x, y = ctypes.c_double(), ctypes.c_double()
        x_pointer, y_pointer = ctypes.byref(x), ctypes.byref(y)
        for index in range(textpage.count_chars()):
            code = pdfium.FPDFText_GetUnicode(textpage, index)
            if code < 32 or code > 0x10FFFF:
                continue
            char = chr(code)
            size = pdfium.FPDFText_GetFontSize(textpage, index)
            if not char.isspace() and (size <= 1 or abs(pdfium.FPDFText_GetCharAngle(textpage, index)) > 0.01):
                continue
            if not pdfium.FPDFText_GetCharOrigin(textpage, index, x_pointer, y_pointer):
                continue
            if not char.isspace():
                fonts[round(size, 1)] += 1
            glyphs.append((y.value, x.value, index, char, size))
        if not fonts:
            return []
        threshold = fonts.most_common(1)[0][0] - 0.55 if minimum_size is None else minimum_size

        rows = []
        for glyph in sorted(glyphs, key=lambda glyph: -glyph[0]):
            if glyph[4] < threshold and not glyph[3].isspace():
                continue
            if not rows or rows[-1][0][0] - glyph[0] > 1.5:
                rows.append([])
            rows[-1].append(glyph)

        lines = []
        for row in rows:
            row.sort(key=lambda glyph: glyph[1])
            pieces = []
            right = None
            for _, left, index, char, size in row:
                if right is not None and left - right > max(1.25, size * 0.17):
                    if pieces and not pieces[-1].isspace() and not char.isspace():
                        pieces.append(" ")
                pieces.append(char)
                right = textpage.get_charbox(index, loose=True)[2]
            text = "".join(pieces).strip()
            if not text.strip(" _-–—*") or text.isdecimal():
                continue
            leading = [glyph[2] for glyph in row if not glyph[3].isspace()][:12]
            bold_start = any(pdfium.FPDFText_GetFontWeight(textpage, index) >= 600 for index in leading)
            lines.append((text, bold_start))
        return lines


def number_key(number: str) -> tuple[int, str]:
    pieces = re.fullmatch(r"(\d+)([A-Z]*)", number)
    return int(pieces[1]), pieces[2]


def table_of_contents(pdf, publication: Publication) -> set[str]:
    contents = set()
    constitution = publication.document == "CONSTITUTION"
    for index in range(3 if constitution else 0, publication.first_page - 1):
        with closing(pdf[index]) as page:
            # The Constitution uses much smaller type for the linked article numbers.
            if constitution:
                with closing(page.get_textpage()) as textpage:
                    headings = textpage.get_text_bounded().splitlines()
            else:
                headings = [text for text, _ in page_lines(page)]
        for text in headings:
            text = text.strip()
            if constitution and text == "SCHEDULES":
                return contents
            text = FRONT_HEADER.sub("", text)
            match = HEADING.match(text)
            if match and 0 < number_key(match["number"])[0] <= publication.last_provision:
                contents.add(match["number"])
    return contents


def split_provisions(pdf, publication: Publication) -> tuple[dict[str, tuple[int, list[str]]], set[str]]:
    expected = table_of_contents(pdf, publication)
    seen = {}
    current = None
    skip_amendment = False
    for index in range(publication.first_page - 1, publication.last_page):
        # The pinned historical scans use smaller body text on these pages.
        minimum = 9.65 if publication.document == "CRPC" else None
        if publication.document == "IPC":
            minimum = {109: 6.5, 110: 9.5}.get(index + 1)
        with closing(pdf[index]) as page:
            lines = page_lines(page, minimum)
        for text, bold_start in lines:
            if current == str(publication.last_provision) and END_MATTER.match(text):
                return seen, expected
            if STATE_NOTE.match(text):
                skip_amendment = True
                continue
            match = HEADING.match(text) if bold_start else None
            number = match["number"] if match else None
            if publication.document == "IPC" and IPC_GOVERNMENT.match(text):
                number = "17"  # The printed heading has no period after its number.
            if number is not None:
                if number_key(number)[0] > publication.last_provision:
                    continue
                # A state variant must not be mistaken for the central text.
                if skip_amendment and number not in expected:
                    continue
                if current is None and number != "1":
                    continue
                if current is not None and number_key(number) <= number_key(current):
                    continue
                current = number
                seen[number] = (index + 1, [])
                skip_amendment = False
            if current is not None and not skip_amendment:
                stripped = text.upper().strip(" []")
                if stripped in {publication.title.upper(), publication.document}:
                    continue
                if publication.document == "CONSTITUTION" and CONSTITUTION_HEADER.fullmatch(stripped):
                    continue
                seen[current][1].append(text)
    return seen, expected


def verify_artifact(entry, root: Path) -> Path:
    path = root / entry["path"]
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != entry["sha256"] or path.stat().st_size != entry["size"]:
        raise ValueError(f"{entry['id']} does not match the acquisition manifest")
    return path


def normalize(acquisition: Path, root: Path = ROOT) -> tuple[list[dict], dict]:
    entries = {entry["id"]: entry for entry in json.loads(acquisition.read_text(encoding="utf-8"))}
    all_records = []
    report = {}
    for identifier, publication in PUBLICATIONS.items():
        entry = entries[identifier]
        path = verify_artifact(entry, root)
        with open_pdf(path) as pdf:
            provisions, expected = split_provisions(pdf, publication)
            if identifier == "L01":
                with closing(pdf[31]) as page, closing(page.get_textpage()) as textpage:
                    page_text = textpage.get_text_bounded().replace("\r\n", "\n")
                    preamble = re.search(r"PREAMBLE\s+WE, THE PEOPLE.*?THIS CONSTITUTION\.", page_text, re.S)
                if preamble is None:
                    raise ValueError("The source PDF is missing the expected Preamble")
                all_records.append({
                    "document_id": publication.document, "title": publication.title,
                    "chapter": "Preamble", "provision_kind": "article", "status": publication.status,
                    "page": 32, "source_url": f"{entry['resolved_url']}#page=32",
                    "source": entry["edition"],
                    "text": re.sub(r"[ \t]{2,}", " ", preamble.group()),
                })
        if "1" not in provisions or str(publication.last_provision) not in provisions:
            raise ValueError(f"{identifier} is missing a required initial or final provision")
        omitted = set(expected) - provisions.keys()
        # If a listed boundary was missed, its text may be inside the prior span.
        # Exclude such spans until the boundary can be checked against the PDF.
        anchors = sorted(provisions, key=number_key)
        withheld = set()
        for number in omitted:
            prior = next((item for item in reversed(anchors) if number_key(item) < number_key(number)), None)
            if prior:
                withheld.add(prior)
        count = 0
        for number, (page, text) in provisions.items():
            if number in withheld:
                continue
            raw = re.sub(r"[ \t]{2,}", " ", "\n".join(text))
            url = entry["resolved_url"]
            if "wipo.int/wipolex/" not in url:
                url = f"{url}#page={page}"
            status = publication.status
            editorial = re.match(r"^\[?\s*\d+[A-Z]*\.\s*\[([^\]]+)](?:[.\s—–]+([^\n]+))?", raw)
            if editorial and re.match(r"^(?:\s*(?:repealed|omitted)\b|\s*rep\.)", editorial[2] or editorial[1], re.I):
                status = "historical" if status == "historical" else "repealed"
            notes = [entry["edition"], "Local transcription; consult the linked edition for notes and schedules."]
            if identifier == "L02" and number == "106":
                status = "unknown"
                notes.append("Section includes an exception in the original commencement notification. Verify subsection applicability.")
            if identifier == "L03" and number == "531":
                notes.append("See the source for repeal and savings. Applicable procedure depends on the proceeding.")
            record = {
                "document_id": publication.document, "title": publication.title, "section": number,
                "provision_kind": "article" if identifier == "L01" else "section",
                "page": page, "source_url": url, "source": " ".join(notes),
                "status": status, "effective_from": publication.starts if status == "in_force" else None,
                "text": raw,
            }
            all_records.append(record)
            count += 1
        report[identifier] = {
            "title": publication.title, "indexed_provisions": count,
            "detected_headings": len(provisions), "contents_headings": len(expected),
            "unmatched_contents_headings": sorted(omitted, key=number_key),
            "withheld_contiguous_spans": sorted(withheld, key=number_key),
            "pdf_pages": entry["pages"],
        }
    return all_records, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    home = workspace_dir()
    parser.add_argument("--acquisition", type=Path, default=home / "data/acquired_sources.json")
    parser.add_argument("--source-root", type=Path, default=home, help="Base directory for source paths in the manifest")
    parser.add_argument("--output", type=Path, default=home / "data/legal/local/official_corpus.json")
    parser.add_argument("--report", type=Path, default=home / "data/legal/normalization_report.json")
    args = parser.parse_args(argv)
    records, report = normalize(args.acquisition, root=args.source_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(records)} provision and preamble records to {args.output}")


if __name__ == "__main__":
    main()
