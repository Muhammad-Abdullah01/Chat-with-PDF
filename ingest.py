import json
import re
from pathlib import Path

import pymupdf

# ---------- Config ----------
ROOT = Path(__file__).resolve().parent.parent
PDF_PATH = ROOT / "data" / "story.pdf"      # rename to story.pdf if you rename the file
OUT_PATH = ROOT / "data" / "pages.json"

# PDF pages (1-indexed) with no useful story text:
# 1 cover, 2 Spanish credits, 3 contents/title, 4 and 8 story title pages, 16 character labels
SKIP_PDF_PAGES = {1, 2, 3, 4, 8, 16}

BOTTOM_CROP = 0.08    # ignore the bottom 8% of the page, where printed page numbers sit
MIN_CHARS = 20        # halves with less text than this are treated as illustration-only

# Known extraction damage, found by reading the raw text (add more as you find them)
MANUAL_FIXES = {
    "tap-taptap": "tap-tap-tap",
    "tap-tap-\ntap": "tap-tap-tap",
}


# ---------- Page mapping ----------
def printed_pages(pdf_page: int) -> tuple[int, int]:
    """PDF page 5 -> printed pages (8, 9). Valid for pdf_page >= 2."""
    left = 2 * (pdf_page - 1)
    return left, left + 1


def section_for(printed_page: int) -> str:
    """Story/section name, stored as metadata for later filtering and citations."""
    if 8 <= printed_page <= 13:
        return "Little Red Riding Hood"
    if 16 <= printed_page <= 25:
        return "Snow White and the Seven Dwarfs"
    if 26 <= printed_page <= 27:
        return "What's a Folktale?"
    if 28 <= printed_page <= 29:
        return "Into the Forest"
    return "Other"


# ---------- Extraction ----------
def half_rects(page: pymupdf.Page) -> tuple[pymupdf.Rect, pymupdf.Rect]:
    """Left and right halves of a spread, with the bottom margin cropped off."""
    r = page.rect
    mid = (r.x0 + r.x1) / 2
    bottom = r.y1 - r.height * BOTTOM_CROP
    left = pymupdf.Rect(r.x0, r.y0, mid, bottom)
    right = pymupdf.Rect(mid, r.y0, r.x1, bottom)
    return left, right


def extract_half(page: pymupdf.Page, rect: pymupdf.Rect) -> str:
    return page.get_text("text", clip=rect)


# ---------- Cleaning (each function does one job) ----------
def normalize_whitespace(text: str) -> str:
    text = text.replace("\u00a0", " ")                 # non-breaking spaces
    text = re.sub(r"[ \t]+", " ", text)                # collapse repeated spaces
    text = re.sub(r" *\n *", "\n", text)               # trim spaces around newlines
    text = re.sub(r"\n{3,}", "\n\n", text)             # max one blank line
    return text.strip()


def apply_manual_fixes(text: str) -> str:
    for wrong, right in MANUAL_FIXES.items():
        text = text.replace(wrong, right)
    return text


def clean_text(text: str) -> str:
    text = apply_manual_fixes(text)
    text = normalize_whitespace(text)
    return text


# ---------- Checks ----------
def digit_only_lines(text: str) -> list[str]:
    """Stray page numbers that survived the crop."""
    return [ln for ln in text.splitlines() if ln.strip().isdigit()]


# ---------- Build ----------
def build_pages() -> list[dict]:
    doc = pymupdf.open(PDF_PATH)
    records, skipped = [], []

    for i, page in enumerate(doc):
        pdf_page = i + 1
        if pdf_page in SKIP_PDF_PAGES:
            skipped.append((pdf_page, "in skip list"))
            continue

        left_rect, right_rect = half_rects(page)
        left_no, right_no = printed_pages(pdf_page)

        for printed_no, rect in ((left_no, left_rect), (right_no, right_rect)):
            raw = extract_half(page, rect)
            text = clean_text(raw)

            if len(text) < MIN_CHARS:
                skipped.append((f"{pdf_page} (printed {printed_no})", "no text"))
                continue

            stray = digit_only_lines(text)
            if stray:
                print(f"WARNING printed page {printed_no}: stray number lines {stray}")

            records.append({
                "pdf_page": pdf_page,
                "printed_page": printed_no,
                "section": section_for(printed_no),
                "text": text,
            })

    print(f"Kept {len(records)} halves (expected 18)")
    print("Skipped:", skipped)
    return records


def save(records: list[dict]) -> None:
    OUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    pages = build_pages()
    save(pages)