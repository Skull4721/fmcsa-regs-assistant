"""FastAPI + Jinja web UI and JSON API."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .answer import DISCLAIMER
from .assistant import Assistant
from .llm import client_from_env

HERE = Path(__file__).parent
EXAMPLES = [
    "How does the 34 hour restart work?",
    "How does the split sleeper berth 7/3 work?",
    "When do I need to take my 30 minute break?",
    "How often do I need a DOT physical?",
    "Can I use a hand-held cell phone while driving a semi?",
    "What do I have to do on a pre-trip before driving?",
    "How long before going on duty can I drink a beer?",
    "What is the minimum tread depth for steer tires?",
]

app = FastAPI(title="FMCSA Regs Assistant")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
templates = Jinja2Templates(directory=HERE / "templates")


@lru_cache(maxsize=1)
def get_assistant() -> Assistant:
    return Assistant.from_env(llm=client_from_env())


@app.get("/", response_class=HTMLResponse)
def index(request: Request, q: str = Query("", max_length=500), llm: bool = False) -> HTMLResponse:
    assistant = get_assistant()
    answer = assistant.ask(q, use_llm=llm) if q.strip() else None
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "q": q,
            "answer": answer,
            "examples": EXAMPLES,
            "as_of": assistant.corpus.as_of,
            "sections": len(assistant.corpus.sections),
            "llm_available": assistant.llm is not None,
            "llm": llm,
            "mode": assistant.retriever.mode,
            "disclaimer": DISCLAIMER,
        },
    )


@app.get("/api/ask")
def api_ask(q: str = Query(..., min_length=1, max_length=500), llm: bool = False) -> JSONResponse:
    return JSONResponse(get_assistant().ask(q, use_llm=llm).to_dict())


@app.get("/api/sections")
def api_sections() -> JSONResponse:
    corpus = get_assistant().corpus
    return JSONResponse(
        {
            "as_of": corpus.as_of,
            "license": corpus.license,
            "sections": [{"section": s.number, "heading": s.heading, "url": s.url} for s in corpus.sections],
        }
    )


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "chunks": len(get_assistant().corpus.chunks)}
