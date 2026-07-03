# 🧠 Agentic RAG — Self-Correcting Retrieval-Augmented Generation

A **live, interactive visualization** of an Agentic RAG pipeline built with [LangGraph](https://github.com/langchain-ai/langgraph), [Groq](https://groq.com/) (Llama 3.3 70B), and a FastAPI + vanilla JS frontend. Watch the AI retrieve, grade, self-correct, and generate answers in real time.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-State_Machine-purple)
![Groq](https://img.shields.io/badge/Groq-Llama_3.3_70B-orange)

---

## ✨ Features

- **Corrective RAG / Self-RAG hybrid** — automatically rewrites queries, grades document relevance, detects hallucinations, and self-corrects
- **Live pipeline visualization** — every node lights up in real time as the pipeline executes
- **Server-Sent Events (SSE)** — streams each step to the browser as it happens
- **Structured LLM grading** — Pydantic-enforced outputs for deterministic routing decisions
- **Loop guards** — hard caps on retries prevent infinite self-correction cycles
- **Web search fallback** — automatically falls back to web search when local retrieval is insufficient
- **Dark glassmorphism UI** — premium design with neon violet/cyan accents and micro-animations

---

## 🏗️ Architecture

```
START
  │
  v
transform_query  ◄───────────────────────────────────┐
  │                                                   │
  v                                                   │ (answer doesn't
retrieve                                              │  resolve the
  │                                                   │  question)
  v                                                   │
grade_documents                                       │
  │ \                                                 │
  │  \──(no relevant docs)──► web_search ─┐           │
  │                                       │           │
  v (relevant docs found)                 v           │
  └──────────────────────────────►  generate ◄────────┘
                                      │  ▲
                    (hallucinated) ────┘  │
                                         │ (max retries hit)
                                         v
                               finalize_best_effort
                                         │
                                         v
                                        END
                    (grounded + answers question) ──► END
```

### Pipeline Nodes

| Node | Purpose |
|------|---------|
| **Transform Query** | Rewrites the user's question into an optimized search query |
| **Retrieve** | Hits the vector store with the optimized query |
| **Grade Documents** | LLM grades each document for relevance (structured output) |
| **Web Search** | Fallback when no local documents pass grading |
| **Generate** | Synthesizes an answer strictly from verified context |
| **Finalize Best Effort** | Wraps the answer with a caveat when retry budget is exhausted |

### Self-Correction Loop

After generation, the pipeline runs two checks:
1. **Hallucination Check** — Is every claim in the answer grounded in the source documents?
2. **Answer Quality Check** — Does the answer actually resolve the user's original question?

If either fails, the pipeline loops back (regenerate or re-retrieve with a rewritten query), up to configurable retry limits.

---

## 📁 Project Structure

```
agentic RAG/
├── main.py              # LangGraph pipeline: nodes, edges, state machine, mock retriever
├── app.py               # FastAPI backend: SSE streaming, API routes, static serving
├── requirements.txt     # Python dependencies
├── .env                 # GROQ_API_KEY (not committed to git)
├── .gitignore           # Excludes .env, __pycache__, etc.
└── static/
    ├── index.html       # Frontend: pipeline diagram, query input, answer display
    ├── style.css        # Dark glassmorphism design system
    └── app.js           # SSE client, UI state management, event rendering
```

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.11+**
- **Groq API Key** — Get one free at [console.groq.com](https://console.groq.com/)

### 1. Clone & Install

```bash
cd "agentic RAG"
pip install -r requirements.txt
```

### 2. Configure API Key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=gsk_your_key_here
```

Or export it directly:

```bash
# Linux/macOS
export GROQ_API_KEY="gsk_..."

# Windows PowerShell
$env:GROQ_API_KEY = "gsk_..."
```

### 3. Run

```bash
python app.py
```

Open **http://localhost:8000** in your browser.

---

## 🔧 Configuration

Key constants in [`main.py`](main.py):

| Constant | Default | Description |
|----------|---------|-------------|
| `MAX_TRANSFORM_RETRIES` | `2` | Max query rewrite + re-retrieve cycles |
| `MAX_GENERATION_RETRIES` | `2` | Max regeneration attempts after hallucination |
| `LLM_MODEL_NAME` | `llama-3.3-70b-versatile` | Groq model for all reasoning steps |

---

## 🌐 API Reference

### `GET /api/health`

Health check endpoint.

```json
{ "status": "ok" }
```

### `POST /api/query`

Streams the RAG pipeline execution as Server-Sent Events.

**Request Body:**

```json
{
  "question": "What's the rate limit for the Nimbus API?",
  "api_key": "gsk_..."  // optional — overrides GROQ_API_KEY env var
}
```

**SSE Event Types:**

| Event | Description |
|-------|-------------|
| `node_transform_query` | Query rewritten for retrieval |
| `node_retrieve` | Documents retrieved from vector store |
| `node_grade_documents` | Documents graded for relevance |
| `node_web_search` | Web search fallback triggered |
| `node_generate` | Answer synthesized from context |
| `node_finalize_best_effort` | Retry budget exhausted |
| `done` | Pipeline complete with final stats |
| `error` | Pipeline error with message |

---

## 📚 Knowledge Base

The project includes a mock knowledge base for a fictional API platform called **Nimbus Cloud**, covering:

- Rate limits & quotas
- OAuth2 authentication
- Pricing tiers
- Enterprise SLA
- Data residency & GDPR
- Webhooks & event delivery
- Official SDKs (Python, JS, Go)
- On-premise deployment

> In production, swap `MockVectorStoreRetriever` for a real vector store (Chroma, Pinecone, Weaviate, pgvector) and `mock_tavily_web_search` for the [Tavily API](https://tavily.com/).

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **LLM** | Groq — Llama 3.3 70B Versatile |
| **Orchestration** | LangGraph (state machine with conditional edges) |
| **Structured Output** | Pydantic models for grading decisions |
| **Backend** | FastAPI + Uvicorn |
| **Streaming** | Server-Sent Events (SSE) |
| **Frontend** | Vanilla HTML/CSS/JS + marked.js for markdown |
| **Design** | Dark glassmorphism, Inter + JetBrains Mono fonts |

---

## 📝 License

This project is provided as-is for educational and demonstration purposes.
