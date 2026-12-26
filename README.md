# Chat with a PDF: RAG from scratch

A small Retrieval-Augmented Generation (RAG) app that answers questions about a PDF **with page citations**, and says "I don't know" when the document doesn't contain the answer.

Built step by step, without LangChain or LlamaIndex, to understand every stage of the pipeline: parsing, chunking, embedding, retrieval, generation, and evaluation.

**Test document:** *Short Stories for Children* (a 32-page illustrated English-learning book published by the Dirección General de Cultura y Educación de la Provincia de Buenos Aires, 2022). It contains two folktales and two short essays, about 2,000 words in total.

---

## How it works

```
INGEST (offline)
PDF → split each two-page spread into left/right pages → clean text
    → chunk by sentences (per section, with overlap)
    → embed (all-MiniLM-L6-v2) → Chroma vector database

QUERY (online)
Question → embed → top-k similar chunks
         → if best score < 0.30: refuse (no LLM call)
         → numbered context + strict prompt → LLM
         → answer with [1], [2] citations → mapped to real page numbers
```

| Stage | File | What it does |
|---|---|---|
| Parse | `src/ingest.py` | Splits spreads into printed pages, crops page-number margins, skips non-content pages, writes `data/pages.json` |
| Chunk | `src/chunk.py` | Sentence-based chunks per section, adjustable size and overlap, tracks `page_start` / `page_end` |
| Embed | `src/embed.py` | Embeds chunks and stores them in Chroma (one collection per setting) |
| Retrieve | `src/retrieve.py` | Top-k search with scores, optional section filter |
| Generate | `src/generate.py` | Prompt, LLM call, citation mapping, refusal logic, disk cache |
| Chat | `src/app.py` | Command-line question loop that prints the answer and sources |
| Evaluate | `src/test_retrieval.py`, `src/eval_generation.py` | Retrieval metrics and a full-pipeline evaluation that separates retrieval failures from generation failures |

---

## Setup

Requires Python 3.10 or newer (developed on 3.14).

```bash
git clone <your-repo-url>
cd <repo-folder>
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### API keys

Copy `.env.example` to `.env` and fill in **one** provider:

```
# Option A: Google Gemini
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_key
LLM_MODEL=model_name_from_ai_studio

# Option B: OpenRouter (use a model id from openrouter.ai/models)
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=your_key
LLM_MODEL=model_id

# Option C: local model with Ollama
LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5:7b
```

`.env` is ignored by Git. Never commit your keys.

### The PDF

Place the PDF at `data/story.pdf` (set `PDF_PATH` at the top of `src/ingest.py` to match). The PDF is not included in this repository. The page map and skip list in `ingest.py` are written for this specific book, so another PDF needs its own `SKIP_PDF_PAGES` and `section_for()` values.

---

## Run it

```bash
python src/ingest.py                      # PDF → data/pages.json
python src/chunk.py --size 200 --overlap 30
python src/embed.py --chunks chunks_200_30.json
python src/app.py                         # ask questions
```

To compare settings, build several variants and test them side by side:

```bash
python src/chunk.py --size 100 --overlap 30
python src/embed.py --chunks chunks_100_30.json
python src/test_retrieval.py chunks_100_30 chunks_200_30      # retrieval metrics
python src/eval_generation.py chunks_200_30 3                 # full pipeline: collection, k
```

Run all commands from the project root.

---

## Design decisions (and the bugs that led to them)

**Two book pages per PDF page.** The PDF is a spread layout, so one PDF page holds two printed pages. Plain extraction produced page numbers in the middle of sentences and wrong citations. The fix is to split each page into left and right halves, crop the bottom 8% where the printed page numbers sit, and compute the printed page number from the PDF page (`left = 2 × (pdf_page − 1)`).

**Chunking by sentence, never across sections.** The end of one story is never glued to the start of the next. Each chunk records `page_start` and `page_end`, because a chunk can span two pages. Two small fixes came from reading the output: a quote-aware merge so spoken lines are not cut in half, and a tail-swallow rule so the last chunk of a section is not a tiny near-duplicate of the previous one.

**Citations come from metadata.** The LLM only writes `[1]`, `[2]`. The code maps those numbers to the retrieved chunks and their real page ranges, so the model can't invent page numbers.

**Two layers of refusal.** A low top retrieval score skips the LLM entirely (catches off-topic questions). For near-topic questions the prompt rule "if the context does not contain the answer, say you don't know" does the work. A score threshold alone can't catch these, because near-topic unanswerable questions score as high as real ones.

**The provider is swappable.** `generate()` is the only function that talks to an LLM, with Gemini, OpenRouter and Ollama supported. Responses are cached on disk by provider, model, prompt and question, so reruns of the evaluation don't spend requests.

---

## Results

Evaluation set: `eval/questions.json`. Factual questions, mirror-rhyme traps (the same verse appears four times), a false-premise question, and unanswerable questions, both off-topic ("capital of France") and near-topic ("names of the seven dwarfs", which the book never gives).

### Retrieval only (first 8 answerable questions, k up to 5)

A question counts as a hit when a retrieved chunk's text contains the answer phrase, not just when its page range overlaps.

| Chunk size | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| 50 words | 3/8 | 6/8 | 7/8 | 0.55 |
| 100 words | 3/8 | 6/8 | 7/8 | 0.55 |
| 200 words | 5/8 | 7/8 | 8/8 | 0.78 |

### Full pipeline (retrieval + generation)

<!-- TODO: fill in from the summary printed by eval_generation.py -->

| Run | Chunk size | k | Retrieval failures | Generation failures | Refusal accuracy |
|---|---|---|---|---|---|
| 1 | 200 | 3 | | | |
| 2 | 200 | 5 | | | |
| 3 | 100 | 3 | | | |
| 4 | 50 | 5 | | | |

### Observations

- Size 200 scored best, but the book has only 21 chunks at size 100 and about 8 at size 200, so `k=5` retrieves more than half of the document. Treat the ranking as a hint, not proof.
- `all-MiniLM-L6-v2` reads only the first 256 tokens, so the longest 200-word chunks are partly cut off when embedded.
- In manual tests the model answered the basket and Woodcutter questions correctly with correct citations, corrected the false premise ("Snow White asked for forgiveness", when the huntsman says it), and refused the Queen's name and the dwarfs' names without using outside knowledge.

---

## Known limitations

- **Rare exact words are missed.** "Who wrote one of the traditional endings, and when?" (answer: Perrault, 1697) fails to retrieve the right chunk, because dense embeddings match the story's topic words and ignore the rare name. Keyword search (BM25) is the standard fix.
- **Partial answers.** When retrieval finds only half the evidence, the model can answer a nearby question instead of saying the rest is missing.
- **Coarse citations.** A 200-word chunk spans several pages, so a cited range like "pages 10-13" is wider than the page that holds the fact.
- **Tiny test set.** With about 13 answerable questions, one question moves a metric by roughly 8 points. Differences between settings are not statistically meaningful.
- **Tiny corpus.** With 21 chunks, retrieval is much easier than on a real 200-page document.
- **One book only.** The page mapping and skip list are hand-tuned for this PDF.

---

## Lessons learned

1. Most RAG bugs are data bugs. Reading the raw extracted text and the actual chunks found problems that no metric would.
2. A fix has to be tested against the real output. A manual cleaning rule for `tap-tap-tap` silently failed because clipped extraction produced different text than full-page extraction.
3. Page-range overlap is a loose hit metric. Checking that the retrieved text contains the answer gave a much more honest score.
4. Retrieval and generation fail differently, and the evaluation must separate them to know what to fix.
5. A similarity threshold only rejects off-topic questions. Near-topic refusals depend on the prompt.

---

## Roadmap

- Add a second, larger document so retrieval has a real choice to make
- Hybrid search: BM25 plus vectors, merged with Reciprocal Rank Fusion
- Cross-encoder reranking (retrieve 20, keep 3)
- A larger evaluation set, including questions written by other people
- Compare a larger embedding model with a 512-token limit

---

## Project structure

```
├── data/              # PDF (not committed), pages.json, chunks_*.json, chroma/ (not committed)
├── eval/
│   └── questions.json # evaluation questions with expected answer phrases
├── src/
│   ├── ingest.py
│   ├── chunk.py
│   ├── embed.py
│   ├── retrieve.py
│   ├── generate.py
│   ├── app.py
│   ├── test_retrieval.py
│   └── eval_generation.py
├── .env.example
├── requirements.txt
└── README.md
```

---

## Source material and licence

The test book is published by the Dirección General de Cultura y Educación de la Provincia de Buenos Aires, marked "Ejemplar de distribución gratuita. Prohibida su venta." It is **not** redistributed here, so obtain it from the publisher. The code in this repository is your own work, so add a licence of your choice (for example MIT) as `LICENSE`.
