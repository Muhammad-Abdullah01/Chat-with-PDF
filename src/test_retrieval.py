import json
from pathlib import Path
import sys

from retrieve import retrieve

ROOT = Path(__file__).resolve().parent.parent
questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))

KS = (1, 3, 5)
THRESHOLD = 0.30   # below this top score, we would answer "I don't know"


def first_correct_rank(hits, needles):
    for rank, h in enumerate(hits, start=1):
        text = h["text"].lower()
        if all(n.lower() in text for n in needles):
            return rank
    return None

collections = sys.argv[1:] or ["chunks_100_30", "chunks_100_30_ctx"]
for collection in collections:
    print(f"\n===== {collection} =====")
    ranks = []
    for item in questions:
        res = retrieve(item["q"], max(KS), collection)
        top = res[0]["score"]
        if item["must_contain"]:
            r = first_correct_rank(res, item["must_contain"])
            ranks.append(r)
            label = str(r) if r else "-"
            print(f"rank={label:<2} top_score={top:.2f} | {item['q'][:60]}")
        else:
            verdict = "refuse" if top < THRESHOLD else "ANSWERS?"
            print(f"{verdict:<9} top_score={top:.2f} | {item['q'][:60]}")

    n = len(ranks)
    for k in KS:
        print(f"Hit@{k}: {sum(1 for r in ranks if r and r <= k)}/{n}")
    print(f"MRR: {sum(1 / r for r in ranks if r) / n:.2f}")
    