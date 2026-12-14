import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGES_PATH = ROOT / "data" / "pages.json"

# Split after . ! ? … (optionally followed by a closing quote) when the next
# sentence starts with a capital or an opening quote.
# "Where are you going?" said the Wolf.  -> stays ONE sentence (lowercase follows)
SENT_SPLIT = re.compile(r'(?<=[.!?…])\s+(?=[“"A-Z])|(?<=[.!?…][”"])\s+(?=[“"A-Z])')


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def word_count(text: str) -> int:
    return len(text.split())


def group_by_section(pages: list[dict]) -> dict[str, list[dict]]:
    sections: dict[str, list[dict]] = {}
    for p in pages:                      # pages.json is already in reading order
        sections.setdefault(p["section"], []).append(p)
    return sections


def build_section_text(halves: list[dict]):
    """Join halves into one flowing text and remember which chars belong to which page."""
    text, spans = "", []
    for h in halves:
        t = re.sub(r"\s+", " ", h["text"]).strip()
        start = len(text)
        text += t + " "
        spans.append((start, start + len(t), h["printed_page"]))
    return text.strip(), spans


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Return (start, end) character spans of sentences."""
    spans, start = [], 0
    for m in SENT_SPLIT.finditer(text):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(text)))
    return [(s, e) for s, e in spans if e > s]


def pages_for_span(start: int, end: int, page_spans) -> list[int]:
    return [pg for ps, pe, pg in page_spans if ps < end and pe > start]

def merge_open_quotes(text, spans, max_words=60):
    merged = []
    for s, e in spans:
        if merged:
            ps, pe = merged[-1]
            prev = text[ps:pe]
            if prev.count("“") > prev.count("”") and word_count(prev) < max_words:
                merged[-1] = (ps, e)
                continue
        merged.append((s, e))
    return merged

def chunk_section(section: str, halves: list[dict], chunk_size: int, overlap: int, source: str):
    text, page_spans = build_section_text(halves)
    sents = merge_open_quotes(text, split_sentences(text))
    n = len(sents)
    words = [word_count(text[s:e]) for s, e in sents]

    chunks, i, num = [], 0, 1
    while i < n:
        # pack sentences until the size limit (always take at least one)
        # If what remains is only slightly over the limit, take it all
        # so we don't create a tiny tail chunk that is mostly overlap.
        remaining = sum(words[i:])
        limit = chunk_size * 1.3 if remaining <= chunk_size * 1.3 else chunk_size
        j, count = i, 0
        while j < n and (count + words[j] <= limit or j == i):
            count += words[j]
            j += 1

        start, end = sents[i][0], sents[j - 1][1]
        pages = pages_for_span(start, end, page_spans)
        chunks.append({
            "chunk_id": f"{slugify(section)}-{num:02d}",
            "source": source,
            "section": section,
            "page_start": min(pages),
            "page_end": max(pages),
            "n_words": count,
            "text": text[start:end],
        })
        num += 1
        if j >= n:
            break

        # step back to create the overlap (whole sentences only)
        k, ov = j, 0
        while k - 1 > i and ov + words[k - 1] <= overlap:
            k -= 1
            ov += words[k]
        i = k
    return chunks


def build_chunks(chunk_size: int, overlap: int) -> list[dict]:
    with open(PAGES_PATH, encoding="utf-8") as f:
        pages = json.load(f)
    all_chunks = []
    for section, halves in group_by_section(pages).items():
        if section == "Other":
            continue
        all_chunks += chunk_section(section, halves, chunk_size, overlap, "story.pdf")
    return all_chunks


def report(chunks: list[dict]) -> None:
    sizes = [c["n_words"] for c in chunks]
    print(f"Chunks: {len(chunks)} | words min/avg/max: "
          f"{min(sizes)}/{sum(sizes)//len(sizes)}/{max(sizes)}")
    for c in chunks:
        flag = "  <-- spans pages" if c["page_start"] != c["page_end"] else ""
        print(f"{c['chunk_id']:<45} p.{c['page_start']}-{c['page_end']}  {c['n_words']:>3}w{flag}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=100)
    ap.add_argument("--overlap", type=int, default=20)
    args = ap.parse_args()

    chunks = build_chunks(args.size, args.overlap)
    report(chunks)

    out = ROOT / "data" / f"chunks_{args.size}_{args.overlap}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print("Saved", out)