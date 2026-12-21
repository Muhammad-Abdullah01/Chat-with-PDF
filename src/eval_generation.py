# src/eval_generation.py
import csv
import json
import sys
import time
from pathlib import Path

from generate import answer, NO_ANSWER

ROOT = Path(__file__).resolve().parent.parent
collection = sys.argv[1] if len(sys.argv) > 1 else "chunks_200_30"
k = int(sys.argv[2]) if len(sys.argv) > 2 else 3

questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
rows = []

for item in questions:
    res = answer(item["q"], k=k, collection=collection)
    needles = [n.lower() for n in item["must_contain"]]
    should_refuse = not needles
    refused = NO_ANSWER.lower() in res["answer"].lower()

    def has_fact(h):
        return all(n in h["text"].lower() for n in needles)

    retrieval_ok = any(has_fact(h) for h in res["sources"]) if needles else None
    citation_ok = any(has_fact(res["sources"][i - 1]) for i in res["cited"]) if needles else None

    rows.append({
        "question": item["q"], "type": item["type"],
        "should_refuse": should_refuse, "refused": refused,
        "retrieval_ok": retrieval_ok, "citation_ok": citation_ok,
        "answer": res["answer"],
    })
    time.sleep(4)   # stay under free-tier rate limits

out = ROOT / "eval" / f"results_{collection}_k{k}.csv"
with open(out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

answerable = [r for r in rows if not r["should_refuse"]]
unanswerable = [r for r in rows if r["should_refuse"]]
print(f"\n{collection} k={k}")
print(f"Refusal accuracy:     {sum(r['refused'] for r in unanswerable)}/{len(unanswerable)}")
print(f"Retrieval failures:   {sum(not r['retrieval_ok'] for r in answerable)}/{len(answerable)}")
print(f"Generation failures:  {sum(r['retrieval_ok'] and (r['refused'] or not r['citation_ok']) for r in answerable)}/{len(answerable)}")
print(f"Saved {out}")