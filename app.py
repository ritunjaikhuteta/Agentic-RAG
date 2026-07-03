"""
FastAPI backend for the Agentic RAG Web Application.

Serves the static frontend and exposes a streaming SSE endpoint that runs
the LangGraph pipeline and emits typed events for every node execution,
grading decision, and final answer.
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import sys
import threading
from pathlib import Path
from typing import AsyncIterator

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ─────────────────────────────────────────────
# Load env & patch GROQ_API_KEY before importing main.py
# ─────────────────────────────────────────────
load_dotenv(dotenv_path=Path(__file__).parent / ".env")  # explicit path — always resolves correctly

# ─────────────────────────────────────────────
# Import and instrument the RAG pipeline
# We monkey-patch each node so it emits SSE events while running.
# ─────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

# We import lazily inside the request handler so get_llm() only fires when
# ANTHROPIC_API_KEY is actually available.

# ─────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────
app = FastAPI(title="Agentic RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────
# Request / response models
# ─────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str
    api_key: str | None = None  # optional override; falls back to GROQ_API_KEY env var


# ─────────────────────────────────────────────
# SSE event helpers
# ─────────────────────────────────────────────
def sse_event(event_type: str, data: dict) -> str:
    """Format a single SSE message."""
    payload = json.dumps({"type": event_type, **data})
    return f"data: {payload}\n\n"


# ─────────────────────────────────────────────
# Pipeline runner (runs in a background thread)
# ─────────────────────────────────────────────
def run_pipeline(question: str, api_key: str | None, event_queue: queue.Queue) -> None:
    """
    Executes the LangGraph RAG pipeline in a thread, emitting structured
    events onto `event_queue` as each node completes.
    Puts None when done (or on error).
    """
    try:
        if api_key:
            os.environ["GROQ_API_KEY"] = api_key

        # Import here so the API key is set before ChatGroq is instantiated
        import main as rag  # noqa: PLC0415

        # Rebuild chains with possibly-new key (module may already be cached)
        rag.QUERY_TRANSFORM_CHAIN = rag.build_query_transform_chain()
        rag.DOCUMENT_GRADER_CHAIN = rag.build_document_grader_chain()
        rag.GENERATION_CHAIN = rag.build_generation_chain()
        rag.HALLUCINATION_GRADER_CHAIN = rag.build_hallucination_grader_chain()
        rag.ANSWER_GRADER_CHAIN = rag.build_answer_grader_chain()

        pipeline_app = rag.build_graph()

        initial_state: rag.GraphState = {
            "original_question": question,
            "question": question,
            "documents": [],
            "generation": "",
            "web_search_needed": False,
            "used_web_search": False,
            "transform_count": 0,
            "generation_count": 0,
        }

        # Accumulate full state across all streamed node outputs so the
        # final "done" event contains every field, not just the last node's.
        final_state: dict = dict(initial_state)

        # Stream node-by-node using LangGraph's stream() API
        for step in pipeline_app.stream(initial_state, stream_mode="updates"):
            for node_name, node_output in step.items():
                final_state.update(node_output)
                event_data = _build_node_event(node_name, node_output)
                event_queue.put(sse_event(event_data["type"], event_data))

        # Emit final stats from the accumulated state (not just last node)
        event_queue.put(sse_event("done", {
            "used_web_search": final_state.get("used_web_search", False),
            "transform_count": final_state.get("transform_count", 0),
            "generation_count": final_state.get("generation_count", 0),
            "generation": final_state.get("generation", ""),
        }))

    except Exception as exc:  # noqa: BLE001
        event_queue.put(sse_event("error", {"message": str(exc)}))
    finally:
        event_queue.put(None)  # sentinel


def _build_node_event(node_name: str, node_output: dict) -> dict:
    """Convert a LangGraph node output dict into a structured SSE event dict."""
    base = {"type": f"node_{node_name}", "node": node_name}

    if node_name == "transform_query":
        base.update({
            "original": node_output.get("original_question", ""),
            "rewritten": node_output.get("question", ""),
            "transform_count": node_output.get("transform_count", 0),
        })

    elif node_name == "retrieve":
        docs = node_output.get("documents", [])
        base.update({
            "doc_count": len(docs),
            "documents": [
                {
                    "id": d.metadata.get("id", "?"),
                    "source": d.metadata.get("source", "?"),
                    "snippet": d.page_content[:200],
                }
                for d in docs
            ],
        })

    elif node_name == "grade_documents":
        docs = node_output.get("documents", [])
        base.update({
            "relevant_count": len(docs),
            "web_search_needed": node_output.get("web_search_needed", False),
            "documents": [
                {
                    "id": d.metadata.get("id", "?"),
                    "source": d.metadata.get("source", "?"),
                    "snippet": d.page_content[:200],
                }
                for d in docs
            ],
        })

    elif node_name == "web_search":
        docs = node_output.get("documents", [])
        base.update({
            "doc_count": len(docs),
            "documents": [
                {
                    "id": d.metadata.get("id", "?"),
                    "source": d.metadata.get("source", "?"),
                    "snippet": d.page_content[:300],
                }
                for d in docs
            ],
        })

    elif node_name == "generate":
        base.update({
            "generation": node_output.get("generation", ""),
            "generation_count": node_output.get("generation_count", 0),
        })

    elif node_name == "finalize_best_effort":
        base.update({
            "generation": node_output.get("generation", ""),
        })

    return base


# ─────────────────────────────────────────────
# SSE generator (async side)
# ─────────────────────────────────────────────
async def sse_generator(question: str, api_key: str | None) -> AsyncIterator[str]:
    """Bridges the sync pipeline thread with the async SSE response."""
    event_queue: queue.Queue = queue.Queue()

    thread = threading.Thread(
        target=run_pipeline,
        args=(question, api_key, event_queue),
        daemon=True,
    )
    thread.start()

    loop = asyncio.get_running_loop()

    while True:
        # Poll the queue without blocking the event loop
        try:
            item = await loop.run_in_executor(None, lambda: event_queue.get(timeout=120))
        except queue.Empty:
            yield sse_event("error", {"message": "Pipeline timed out after 120 s"})
            break

        if item is None:  # sentinel → pipeline finished
            break

        yield item

    thread.join(timeout=5)


# ─────────────────────────────────────────────
# API routes
# ─────────────────────────────────────────────
@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.post("/api/query")
async def query_endpoint(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")

    # Prefer env var; allow UI-supplied key as override
    effective_key = request.api_key or os.environ.get("GROQ_API_KEY")
    if not effective_key:
        raise HTTPException(
            status_code=400,
            detail="GROQ_API_KEY not set. Pass api_key in the request body or set the environment variable.",
        )

    return StreamingResponse(
        sse_generator(request.question, effective_key),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ─────────────────────────────────────────────
# Serve static frontend (must come after API routes)
# ─────────────────────────────────────────────
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("Starting Agentic RAG Web App at http://localhost:8000")
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
