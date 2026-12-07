# FMCSA Regs Assistant

[![CI](https://github.com/Skull4721/fmcsa-regs-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/Skull4721/fmcsa-regs-assistant/actions/workflows/ci.yml)

A question-answering tool for the Federal Motor Carrier Safety Regulations (49 CFR). Every answer is the **exact regulation text with its § citation and a link to eCFR**. If the regulations don't cover the question, it says **"I can't find that in the regulations."** and does not guess.

I wrote it as a CDL driver: drivers and dispatchers ask about these rules every day ("does the 34 restart reset my 70?", "how does the split sleeper work?"), and the answers usually come from memory or from a forum, not the regulation itself.

![Answered question with cited regulation text](docs/screenshot-answer.png)

| "Not found" instead of a guess | Split sleeper berth answer |
|---|---|
| ![Not found response](docs/screenshot-not-found.png) | ![Split sleeper answer](docs/screenshot-split-sleeper.png) |

> **Not legal advice.** Regulations change. Check the current text on [eCFR](https://www.ecfr.gov/current/title-49/subtitle-B/chapter-III/subchapter-B) and FMCSA guidance before acting. FMCSA interpretations and guidance documents are **not** included.

## Features

- **Ingestion from the official source.** `regs_assistant.ingest` downloads parts from the eCFR versioner API (`/api/versioner/v1/full/{date}/title-49.xml?part=N`) using the title's `up_to_date_as_of` date, and writes a manifest with source URLs and the retrieval date.
- **Paragraph-aware parsing.** eCFR XML stores paragraphs flat. The parser rebuilds the nesting from the markers, (a) → (1) → (i) → (A) → italic (*1*), including the hard cases: chained markers (`(g) Sleeper berths—(1) …—(i) General.`), `(i)` meaning the letter i or roman one, notes, and numbered items inside definitions.
- **Chunking by paragraph tree.** A chunk is a whole top-level paragraph (e.g. all of § 395.3(a)) when it fits in 1,200 characters. Longer ones are split into their children, and each piece carries its parent's lead-in as context. Every chunk has its section, heading, eCFR deep link (`#p-395.3(a)(2)`) and as-of date.
- **Hybrid retrieval.** BM25 (written here, no dependency) is always on. Dense embeddings are optional and sit behind a small `Embedder` interface, merged with reciprocal rank fusion. A deterministic hashing embedder ships for offline testing. A sentence-transformers adapter is used only if the model is already cached locally; nothing is downloaded.
- **Trucker vocabulary.** 38 synonym rules map shop talk onto the regulation's own wording: "34 restart", "split sleeper", "DOT physical", "pre-trip", "on duty not driving", "logbook", "med card", "DVIR", "weed", and more. Expansions are added at half weight, and the original words are kept.
- **Refuses when unsure.** "Not found" fires when the best passage scores below a BM25 threshold or covers less than half of the question's key words. Words handled by a synonym rule count as covered when the passage contains the regulation wording.
- **Offline extractive answers by default.** The app shows the top passages with highlighted terms and a template summary that quotes one sentence verbatim from the top passage. It never writes new regulatory language.
- **Optional LLM mode.** Set `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`. The prompt shows the model only the retrieved passages and requires a § citation on every claim. A **post-check** parses each cited § and rejects the answer if any citation is not part of the retrieved set, or if there are no citations. The extractive answer is shown instead, with a warning. Tested with a fake client.
- **Evaluation harness** with 44 in-scope driver/dispatcher questions and 8 out-of-scope ones, plus a CI gate on retrieval quality.
- **Web UI** (FastAPI + Jinja, server-rendered, no JavaScript) and a JSON API (`/api/ask`, `/api/sections`, `/healthz`), plus a CLI.

## Evaluation (measured)

Measured on the bundled corpus (23 sections, 162 chunks, as of 2026-12-03) with `python -m regs_assistant eval`. A hit means the expected **section** appears in the ranked list of distinct sections. Raw reports are in [`docs/eval-*.json`](docs/).

| Retrieval mode | hit@1 | hit@3 | MRR | In-scope answered | Out-of-scope refused |
|---|---|---|---|---|---|
| BM25 + synonyms (default) | **0.795** | **0.955** | **0.886** | 44/44 | 8/8 |
| BM25 + synonyms + hashing embedder (RRF) | 0.773 | 0.977 | 0.866 | 43/44 | 8/8 |
| BM25, synonyms off (ablation) | 0.591 | 0.864 | 0.738 | 38/44 | 8/8 |

What the numbers show:
- The synonym map is worth about +20 points of hit@1 on this set. Driver wording ("34 restart", "med card", "weed") rarely matches the regulation's wording.
- The hashing embedder is a character-trigram baseline, not a semantic model. It trades a little hit@1 for hit@3, so it stays off by default.
- The usual miss is § 395.1 (exceptions) outranking § 395.3 (the core limits), because § 395.1 repeats the same vocabulary across many paragraphs. The right section is still in the top 3 for 42 of 44 questions.
- **Caveat:** I wrote the questions and tuned the synonym map and thresholds on the same 52 questions, so these figures are optimistic. Treat them as a regression baseline, not a benchmark. A held-out set written by other drivers would be the honest next step.

**CI gate:** `tests/test_eval_web_cli.py::test_retrieval_quality_does_not_regress` fails if hit@3, MRR or out-of-scope refusal drops more than 0.03 below [`data/eval/baseline.json`](data/eval/baseline.json).

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[eCFR versioner API<br/>title-49.xml?part=N] -->|ingest.py| B[part-NNN.xml + manifest.json]
        B --> C[xml_parser.py<br/>sections + paragraph paths]
        C --> D[chunking.py<br/>paragraph-tree chunks]
    end
    subgraph Query
        Q[Question] --> N[synonyms.py<br/>trucker vocabulary]
        N --> R[retriever.py<br/>BM25 + optional embeddings, RRF]
        D --> R
        R --> T{score and coverage<br/>above threshold?}
        T -- no --> NF["I can't find that in the regulations."]
        T -- yes --> X[answer.py<br/>passages + highlights + quoted summary]
        X --> L{LLM key set<br/>and requested?}
        L -- no --> OUT[Cited answer cards]
        L -- yes --> P[llm.py<br/>grounded prompt]
        P --> V{every cited §<br/>was retrieved?}
        V -- yes --> OUT
        V -- no --> W[withhold LLM text,<br/>show extractive + warning] --> OUT
    end
    OUT --> UI[FastAPI + Jinja UI / JSON API / CLI]
```

Pure logic (parsing, nesting, chunking, BM25, synonyms, coverage, citation checking, metrics) takes plain Python values and never touches the network or disk. I/O sits at the edges: `corpus.py` reads files, `ingest.fetch` and the two LLM clients make HTTP calls, and `web.py`/`__main__.py` handle the interfaces.

```
src/regs_assistant/
  designations.py  paragraph-marker nesting ((a)(1)(i)(A)(1), ambiguous (i))
  xml_parser.py    eCFR XML -> Section/Paragraph (defusedxml)
  chunking.py      paragraph tree -> chunks with context, links, as-of date
  text.py          tokenizer + light stemmer
  synonyms.py      trucker/dispatcher vocabulary -> regulation wording
  bm25.py          Okapi BM25 with weighted query terms
  embeddings.py    Embedder interface, hashing baseline, optional sentence-transformers
  retriever.py     hybrid ranking + not-found decision
  answer.py        extractive answer, highlighting, quoted summary
  llm.py           grounded prompt, citation post-check, Anthropic/OpenAI clients
  evaluation.py    hit@k, MRR, refusal rates
  ingest.py        eCFR download (fetcher injectable for tests)
  web.py           FastAPI app + templates
data/corpus/       bundled official text (XML) + manifest.json
data/eval/         questions.jsonl, baseline.json
```

## Run it locally

Requires Python 3.11+. No database, no API key, no network needed.

**Windows (PowerShell)**
```powershell
git clone https://github.com/Skull4721/fmcsa-regs-assistant.git
cd fmcsa-regs-assistant
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m regs_assistant serve        # http://127.0.0.1:8125
```

**macOS / Linux**
```bash
git clone https://github.com/Skull4721/fmcsa-regs-assistant.git
cd fmcsa-regs-assistant
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
python -m regs_assistant serve        # http://127.0.0.1:8125
```

The home page lists example questions you can click, including one that is out of scope, so you can see the refusal.

**CLI**
```bash
python -m regs_assistant ask "how does the split sleeper work"
python -m regs_assistant ask --json "can I use my phone while driving"
python -m regs_assistant eval                          # prints hit@1, hit@3, MRR
python -m regs_assistant eval --embeddings hashing     # hybrid mode
python -m regs_assistant eval --no-synonyms            # ablation
```

**Optional LLM mode:** copy `.env.example`, then set `ANTHROPIC_API_KEY` (or `OPENAI_API_KEY`) in your shell. Run `ask --llm`, or tick "LLM summary" in the UI. Keys are read from the environment only and are never written anywhere.

**Full corpus from eCFR:** on a machine with internet access:
```bash
python -m regs_assistant ingest --out data/raw --parts 382 383 391 392 393 395 396
FMCSA_CORPUS_DIR=data/raw python -m regs_assistant serve
```

## Tests

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check .
pytest --cov
```

82 tests, 97% line coverage. They cover:
- XML parsing and paragraph nesting, including chained markers, notes, and letter `(i)` vs roman `(i)` with lookahead
- chunking: tree grouping, splitting with context, definition items, unique IDs, eCFR deep links
- synonym normalization: word boundaries, so "ice" does not fire inside "service"
- BM25 ranking on known queries, the not-found threshold, and hybrid mode
- the LLM citation post-check using a fake client: grounded, unretrieved §, no citations, refusal, network failure
- the evaluation harness and the quality gate
- ingestion with a fake fetcher, the web pages, the API and the CLI

CI (`.github/workflows/ci.yml`) runs lint, tests with an 85% coverage floor, and the evaluation report. It needs no secrets.

## About the bundled data

- **Source:** eCFR (Office of the Federal Register / GPO), Title 49, **up to date as of 2026-12-03**, retrieved 2026-12-05. The CFR is a U.S. Government work and is **public domain** (17 U.S.C. 105).
- **Included (23 sections):** §§ 382.201–382.217 (alcohol and drug prohibitions), 391.11, 391.45, 392.3, 392.5, 392.16, 392.80, 392.82, 395.1 (paragraphs (a)–(t)), 395.2, 395.3, 395.5, 395.8, 395.13, 396.11 and 396.13. `data/corpus/manifest.json` lists each section's source URL.
- **How it was captured:** the build sandbox could not reach ecfr.gov directly. Each section was opened in a browser from the eCFR versioner/renderer API and saved in eCFR's own XML structure (`DIV8`/`HEAD`/`P`/`I`). The wording is as published, including a typo in the original § 392.5(c) ("provisons"). No regulation text was written from memory.
- **Left out:** graph-grid images and the worked example in § 395.8, editorial notes, § 395.1(u) onward, Part 383 (CDL) and Part 393 (equipment). `ingest` pulls all of them from the API.

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.11+ |
| Web | FastAPI, Uvicorn, Jinja2 |
| Search | BM25 keyword retrieval with trucking synonyms, optional dense embeddings fused by reciprocal rank fusion |
| Data | eCFR XML for 49 CFR Parts 382, 391, 392, 395 and 396 (parsed safely with defusedxml) |
| Evaluation | Question set with retrieval accuracy reports |
| Quality | pytest, Ruff |
| CI | GitHub Actions |

## What CI checks

Every push and pull request runs [GitHub Actions](.github/workflows/ci.yml):

- **Test**: Lint; Tests (includes the retrieval-quality gate); Evaluation report

## Design decisions and trade-offs

- **Extractive first.** For regulations, a confident paraphrase that is slightly wrong is worse than no answer. The default mode only shows published text, and the LLM is an optional layer that has to prove its citations.
- **Section-level metrics.** A driver needs the right section and will read the paragraph. Paragraph-level relevance labels would need much more labeling than one person can do well.
- **BM25 written here** instead of `rank_bm25`. It's about 30 lines, supports weighted query terms for synonym expansions, and has no dependency to pin.
- **Two-part refusal test.** BM25 scores aren't comparable across queries, so the score threshold is paired with key-word coverage. In practice coverage does most of the work: off-topic questions often score well on one common word ("tires", "Texas") but cover few of the asker's words.
- **No auto-downloaded models.** The embedding interface is there and tested, but the default build runs fully offline with predictable results.
- **defusedxml** for parsing, because downloaded XML is untrusted input.

## Limitations

- The bundled corpus is a subset (23 sections). Questions about tires, brakes, CDL classes or endorsements get "not found" until you run `ingest`.
- No FMCSA guidance or interpretations, which is where questions like personal conveyance and yard moves are answered.
- The synonym map and thresholds were tuned on the evaluation questions (see the caveat above).
- Cross-references aren't followed. § 395.3 says "except as provided in § 395.1", but exceptions are only shown if they also rank highly.
- The stemmer is simple, and the not-found decision can be fooled by questions that reuse regulation vocabulary for something the regulation doesn't address.
- The LLM clients were not run against live APIs here (no keys in this environment). Their behavior is covered through the fake-client tests and the post-check.

## Ideas for later

- Bundle FMCSA's official HOS guidance Q&A as a separate, clearly labelled source
- Follow "except as provided in §" cross-references and show related exceptions under the answer
- A held-out evaluation set written by other drivers and dispatchers, with paragraph-level labels
- Diff the corpus between eCFR versions and flag answers whose text changed since the as-of date
- A cross-encoder re-ranker for the top 20, behind the same interface as the embedder

## License

Code: MIT. Regulation text in `data/corpus/`: public domain (U.S. Government work).
