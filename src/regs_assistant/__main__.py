"""Command line: ask, eval, ingest, serve."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .corpus import PACKAGE_ROOT, load_corpus
from .embeddings import embedder_from_name

EVAL_FILE = PACKAGE_ROOT / "data" / "eval" / "questions.jsonl"


def _cmd_ask(args: argparse.Namespace) -> int:
    from .assistant import Assistant
    from .llm import client_from_env

    assistant = Assistant.from_env(args.corpus, llm=client_from_env() if args.llm else None)
    answer = assistant.ask(" ".join(args.question), use_llm=args.llm)
    if args.json:
        print(json.dumps(answer.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(answer.llm_text or answer.summary)
    for p in answer.passages:
        print(f"\n{p.citation} — {p.chunk.section_heading}\n{p.chunk.text}\n{p.chunk.url}")
    for w in answer.warnings:
        print(f"\n[warning] {w}")
    if not answer.found and answer.reason:
        print(f"({answer.reason})")
    print(f"\nRegulation text as of {answer.as_of}. Not legal advice.")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from .evaluation import evaluate, load_questions
    from .retriever import Retriever

    corpus = load_corpus(args.corpus)
    retriever = Retriever(
        corpus.chunks,
        embedder=embedder_from_name(args.embeddings),
        synonyms={} if args.no_synonyms else None,
    )
    report = evaluate(retriever, load_questions(args.questions))
    data = report.to_dict()
    data["synonyms"] = not args.no_synonyms
    data["corpus_as_of"] = corpus.as_of
    data["chunks"] = len(corpus.chunks)
    print(json.dumps(data, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    from .ingest import ingest

    manifest = ingest(args.out, tuple(args.parts))
    print(f"Saved {len(manifest['sections'])} sections as of {manifest['as_of']} to {args.out}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:  # pragma: no cover - starts a server
    import uvicorn

    uvicorn.run("regs_assistant.web:app", host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="regs_assistant", description="FMCSR question answering")
    parser.add_argument("--corpus", default=None, help="corpus directory (default: data/corpus)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ask = sub.add_parser("ask", help="ask a question")
    ask.add_argument("question", nargs="+")
    ask.add_argument("--llm", action="store_true", help="use ANTHROPIC_API_KEY / OPENAI_API_KEY if set")
    ask.add_argument("--json", action="store_true")
    ask.set_defaults(func=_cmd_ask)

    ev = sub.add_parser("eval", help="run the retrieval evaluation")
    ev.add_argument("--questions", default=str(EVAL_FILE))
    ev.add_argument("--embeddings", default=None, help="none | hashing | sentence-transformers[:model]")
    ev.add_argument("--no-synonyms", action="store_true")
    ev.add_argument("--out", default=None)
    ev.set_defaults(func=_cmd_eval)

    ing = sub.add_parser("ingest", help="download parts from the eCFR API")
    ing.add_argument("--out", default="data/raw")
    ing.add_argument("--parts", nargs="+", default=["382", "383", "391", "392", "393", "395", "396"])
    ing.set_defaults(func=_cmd_ingest)

    srv = sub.add_parser("serve", help="run the web UI")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8125)
    srv.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
