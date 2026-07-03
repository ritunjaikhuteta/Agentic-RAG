r"""
Agentic RAG System with Self-Correction (LangGraph)
=====================================================

Architecture (a "Corrective RAG" / "Self-RAG" hybrid state machine):

    START
      |
      v
  transform_query  <---------------------------------------+
      |                                                     |
      v                                                     | (answer doesn't
   retrieve                                                 |  resolve the
      |                                                     |  question)
      v                                                     |
  grade_documents                                           |
      | \                                                   |
      |  \--(no relevant docs)--> web_search --+             |
      |                                        |             |
      v (relevant docs found)                  v             |
      +----------------------------------->  generate <------+
                                                |  ^
                              (hallucinated) ---+  |
                                                    | (max retries hit)
                                                    v
                                          finalize_best_effort
                                                    |
                                                    v
                                                   END
                              (grounded + answers question) --> END

Design goals satisfied:
  - TypedDict-enforced graph state
  - Structured (Pydantic) outputs for every grading decision -> deterministic routing
  - Explicit conditional edges (no hidden branching)
  - Loop guards to prevent infinite self-correction cycles
  - Mock vector retriever + mock web-search tool (Tavily-shaped) with realistic data,
    swappable for real implementations behind the same interface
  - Verified-context-only generation + a post-hoc hallucination/groundedness check

Install:
    pip install -U langgraph langchain-core langchain-groq pydantic typing-extensions

Run:
    export GROQ_API_KEY="gsk_..."
    python main.py
"""

from __future__ import annotations

import os
import sys
from typing import List, Literal, Optional

from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langgraph.graph import StateGraph, START, END

try:
    from langchain_groq import ChatGroq
except ImportError:  # pragma: no cover - dependency hint for the user
    print(
        "Missing dependency: langchain-groq. Install with:\n"
        "    pip install -U langchain-groq",
        file=sys.stderr,
    )
    raise


# =============================================================================
# 1. CONFIGURATION / LOOP GUARDS
# =============================================================================

# Hard caps on self-correction cycles so the graph can never spin forever.
MAX_TRANSFORM_RETRIES = 2   # times we're allowed to re-write the query and re-retrieve
MAX_GENERATION_RETRIES = 2  # times we're allowed to regenerate after a hallucination flag

# Model used for every reasoning step in the graph (rewriting, grading, generating).
# llama-3.3-70b-versatile supports tool-calling and structured outputs on Groq.
LLM_MODEL_NAME = "llama-3.3-70b-versatile"


def get_llm(temperature: float = 0.0) -> ChatGroq:
    """
    Factory for the LLM client. Centralizing this makes it trivial to swap providers
    (e.g., ChatOpenAI, ChatVertexAI) without touching node logic.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY is not set. Export it before running, e.g.\n"
            "    export GROQ_API_KEY='gsk_...'"
        )
    return ChatGroq(model=LLM_MODEL_NAME, temperature=temperature, api_key=api_key)


# =============================================================================
# 2. GRAPH STATE
# =============================================================================

class GraphState(TypedDict):
    """
    The single source of truth passed between every node in the graph.
    Using a TypedDict (rather than loose kwargs) makes every node's contract explicit
    and lets LangGraph validate/merge state deterministically across the run.
    """
    original_question: str      # the user's raw input, preserved for final grading
    question: str                # the *current* working query (mutated by transform_query)
    documents: List[Document]    # verified context currently held by the graph
    generation: str              # the latest synthesized answer
    web_search_needed: bool      # set by grade_documents when local retrieval is insufficient
    used_web_search: bool        # trace flag: did this run ever fall back to web search?
    transform_count: int         # loop guard: how many times we've rewritten+re-retrieved
    generation_count: int        # loop guard: how many times we've (re)generated an answer


# =============================================================================
# 3. STRUCTURED OUTPUT SCHEMAS FOR GRADING NODES
# =============================================================================

class GradeDocument(BaseModel):
    """Structured relevance verdict for a single retrieved document."""
    binary_score: Literal["yes", "no"] = Field(
        description="'yes' if the document contains information relevant to the question, else 'no'."
    )
    reasoning: str = Field(description="One-sentence justification for the score.")


class GradeHallucination(BaseModel):
    """Structured groundedness verdict: is the generation supported by the provided documents?"""
    binary_score: Literal["yes", "no"] = Field(
        description="'yes' if every factual claim in the generation is supported by the documents, else 'no'."
    )
    reasoning: str = Field(description="One-sentence justification for the score.")


class GradeAnswer(BaseModel):
    """Structured verdict: does the (grounded) generation actually resolve the user's question?"""
    binary_score: Literal["yes", "no"] = Field(
        description="'yes' if the generation adequately answers the original question, else 'no'."
    )
    reasoning: str = Field(description="One-sentence justification for the score.")


# =============================================================================
# 4. MOCK RETRIEVAL LAYER (swap for a real VectorStore + web-search API in prod)
# =============================================================================

# A small internal knowledge base for a fictional API platform, "Nimbus Cloud".
# In production this would be embedded and stored in Chroma / Pinecone / Weaviate / pgvector,
# and `MockVectorStoreRetriever` would become `vectorstore.as_retriever(...)`.
NIMBUS_KNOWLEDGE_BASE: List[Document] = [
    Document(
        page_content=(
            "Nimbus Cloud REST API rate limits: Free tier is capped at 60 requests per minute "
            "and 10,000 requests per day. Pro tier allows 600 requests per minute and 500,000 "
            "requests per day. Enterprise tier has custom, negotiated limits. Exceeding the limit "
            "returns HTTP 429 with a Retry-After header."
        ),
        metadata={"source": "docs/api/rate-limits.md", "id": "kb-1"},
    ),
    Document(
        page_content=(
            "Authenticating with Nimbus Cloud: all API requests require a Bearer token in the "
            "Authorization header. Tokens are issued via OAuth2 client-credentials flow and expire "
            "after 24 hours. Refresh tokens are valid for 30 days."
        ),
        metadata={"source": "docs/api/authentication.md", "id": "kb-2"},
    ),
    Document(
        page_content=(
            "Nimbus Cloud pricing: Free tier is $0/mo with limited quota. Pro tier is $49/mo per "
            "seat and includes priority support. Enterprise tier is custom-priced and includes an "
            "SLA, dedicated infrastructure, and a named solutions engineer."
        ),
        metadata={"source": "docs/billing/pricing.md", "id": "kb-3"},
    ),
    Document(
        page_content=(
            "Nimbus Cloud SLA: Enterprise customers are guaranteed 99.95% uptime measured monthly. "
            "Service credits of 10% to 30% of monthly fees are issued for downtime beyond the SLA "
            "threshold, per the standard Enterprise Agreement."
        ),
        metadata={"source": "docs/legal/sla.md", "id": "kb-4"},
    ),
    Document(
        page_content=(
            "Data residency on Nimbus Cloud: customer data can be pinned to us-east-1, eu-west-1, "
            "or ap-southeast-1 at provisioning time. Cross-region replication is opt-in and disabled "
            "by default for GDPR compliance."
        ),
        metadata={"source": "docs/security/data-residency.md", "id": "kb-5"},
    ),
    Document(
        page_content=(
            "Nimbus Cloud webhooks: events (job.completed, job.failed, invoice.paid) are POSTed to "
            "a configured endpoint with an HMAC-SHA256 signature in the X-Nimbus-Signature header. "
            "Failed deliveries are retried with exponential backoff for up to 24 hours."
        ),
        metadata={"source": "docs/api/webhooks.md", "id": "kb-6"},
    ),
    Document(
        page_content=(
            "Nimbus Cloud official SDKs are published for Python (pip install nimbus-sdk), "
            "TypeScript/JavaScript (npm install @nimbus/sdk), and Go (go get nimbus.dev/sdk). "
            "All SDKs are auto-generated from the OpenAPI 3.1 spec and versioned in lockstep with the API."
        ),
        metadata={"source": "docs/sdks/overview.md", "id": "kb-7"},
    ),
    Document(
        page_content=(
            "Nimbus Cloud on-premise deployment (Enterprise only): ships as a Helm chart for "
            "Kubernetes 1.27+, requires PostgreSQL 14+ and Redis 7+ as external dependencies, and "
            "supports air-gapped installs via a signed offline bundle."
        ),
        metadata={"source": "docs/deploy/on-prem.md", "id": "kb-8"},
    ),
]


class MockVectorStoreRetriever:
    """
    Simulates a semantic vector-store similarity search using lightweight keyword-overlap
    scoring instead of real embeddings, so this script has zero external service dependencies.

    Swap this whole class for something like:
        vectorstore = Chroma(embedding_function=OpenAIEmbeddings(), persist_directory=...)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    """

    def __init__(self, documents: List[Document], top_k: int = 4, min_score: float = 0.15):
        self._documents = documents
        self.top_k = top_k
        self.min_score = min_score  # below this, we treat the doc as "not found" (forces fallback)

    @staticmethod
    def _tokenize(text: str) -> set:
        return {w.strip(".,?!:;\"'()").lower() for w in text.split() if len(w) > 2}

    def _score(self, query: str, doc: Document) -> float:
        q_tokens = self._tokenize(query)
        d_tokens = self._tokenize(doc.page_content)
        if not q_tokens or not d_tokens:
            return 0.0
        overlap = q_tokens & d_tokens
        return len(overlap) / len(q_tokens)

    def invoke(self, query: str) -> List[Document]:
        """Returns up to `top_k` documents scoring above `min_score`, best first."""
        scored = [(self._score(query, doc), doc) for doc in self._documents]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [doc for score, doc in scored if score >= self.min_score][: self.top_k]


def mock_tavily_web_search(query: str) -> List[Document]:
    """
    Simulates a call to a web search API such as Tavily.
    In production, replace with:
        from langchain_community.tools.tavily_search import TavilySearchResults
        results = TavilySearchResults(max_results=3).invoke({"query": query})
    """
    print(f"      [mock web search] querying public web for: {query!r}")
    snippet = (
        f"Public web summary for '{query}': this topic is not covered by Nimbus Cloud's internal "
        "documentation. Based on general public information available online, no Nimbus-specific "
        "detail exists for this query. Treat this as unverified, general-purpose context only."
    )
    return [Document(page_content=snippet, metadata={"source": "web_search (mock Tavily)", "id": "web-1"})]


VECTOR_RETRIEVER = MockVectorStoreRetriever(NIMBUS_KNOWLEDGE_BASE)


# =============================================================================
# 5. LLM CHAINS (one per reasoning step, each with a tightly scoped prompt)
# =============================================================================

def build_query_transform_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a query optimization specialist for a semantic search system over "
                "Nimbus Cloud's product documentation. Rewrite the user's question into a concise, "
                "keyword-rich search query optimized for retrieval. Remove filler words, resolve "
                "ambiguous pronouns, and surface the core technical intent. "
                "Return ONLY the rewritten query, nothing else.",
            ),
            ("human", "Original question: {question}"),
        ]
    )
    return prompt | get_llm(temperature=0.0) | StrOutputParser()


def build_document_grader_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a strict relevance grader. Given a user question and a single retrieved "
                "document, decide whether the document contains information that would help answer "
                "the question. Be conservative: if the document is only tangentially related, "
                "score it 'no'.",
            ),
            ("human", "Question: {question}\n\nDocument:\n{document}"),
        ]
    )
    return prompt | get_llm(temperature=0.0).with_structured_output(GradeDocument)


def build_generation_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a precise technical assistant. Answer the user's question using ONLY the "
                "provided context. If the context includes web-search results explicitly marked as "
                "unverified, state that clearly and hedge appropriately. Never invent facts that are "
                "not present in the context. Cite the source id (e.g. [kb-1]) for each claim you make.",
            ),
            ("human", "Question: {question}\n\nContext:\n{context}"),
        ]
    )
    return prompt | get_llm(temperature=0.1) | StrOutputParser()


def build_hallucination_grader_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a rigorous fact-checker. Given a set of source documents and a generated "
                "answer, determine whether every factual claim in the answer is directly supported "
                "by the documents. Any claim not traceable to the documents means the answer is NOT grounded.",
            ),
            ("human", "Documents:\n{documents}\n\nGenerated answer:\n{generation}"),
        ]
    )
    return prompt | get_llm(temperature=0.0).with_structured_output(GradeHallucination)


def build_answer_grader_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You determine whether a generated answer actually resolves the user's original "
                "question (as opposed to being grounded-but-off-topic or incomplete).",
            ),
            ("human", "Original question: {question}\n\nGenerated answer:\n{generation}"),
        ]
    )
    return prompt | get_llm(temperature=0.0).with_structured_output(GradeAnswer)


# Chains are lazily initialized on first use to avoid crashing at import time
# when GROQ_API_KEY is not yet set (e.g., during uvicorn reload or app.py startup).
QUERY_TRANSFORM_CHAIN: Optional[object] = None
DOCUMENT_GRADER_CHAIN: Optional[object] = None
GENERATION_CHAIN: Optional[object] = None
HALLUCINATION_GRADER_CHAIN: Optional[object] = None
ANSWER_GRADER_CHAIN: Optional[object] = None


def _ensure_chains_initialized() -> None:
    """Lazily build all LLM chains on first use."""
    global QUERY_TRANSFORM_CHAIN, DOCUMENT_GRADER_CHAIN, GENERATION_CHAIN
    global HALLUCINATION_GRADER_CHAIN, ANSWER_GRADER_CHAIN
    if QUERY_TRANSFORM_CHAIN is None:
        QUERY_TRANSFORM_CHAIN = build_query_transform_chain()
        DOCUMENT_GRADER_CHAIN = build_document_grader_chain()
        GENERATION_CHAIN = build_generation_chain()
        HALLUCINATION_GRADER_CHAIN = build_hallucination_grader_chain()
        ANSWER_GRADER_CHAIN = build_answer_grader_chain()


# =============================================================================
# 6. GRAPH NODES
# =============================================================================

def transform_query_node(state: GraphState) -> GraphState:
    """Rewrites the working query into an optimized search query. Increments the retry guard."""
    _ensure_chains_initialized()
    print("\n[NODE] transform_query")
    try:
        rewritten = QUERY_TRANSFORM_CHAIN.invoke({"question": state["original_question"]}).strip()
    except Exception as exc:  # noqa: BLE001 - surface a clean, actionable error to the caller
        raise RuntimeError(f"Query transformation failed: {exc}") from exc

    print(f"   original: {state['original_question']!r}")
    print(f"   rewritten: {rewritten!r}")
    return {
        "question": rewritten,
        "transform_count": state["transform_count"] + 1,
    }


def retrieve_node(state: GraphState) -> GraphState:
    """Hits the (mock) vector store with the current working query."""
    print("[NODE] retrieve")
    try:
        docs = VECTOR_RETRIEVER.invoke(state["question"])
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Vector store retrieval failed: {exc}") from exc

    print(f"   retrieved {len(docs)} candidate document(s)")
    return {"documents": docs, "web_search_needed": False}


def grade_documents_node(state: GraphState) -> GraphState:
    """
    Grades each retrieved document for relevance using structured LLM output.
    Filters out irrelevant docs; if none survive, flags that web search fallback is needed.
    """
    _ensure_chains_initialized()
    print("[NODE] grade_documents")
    relevant_docs: List[Document] = []
    for doc in state["documents"]:
        try:
            grade: GradeDocument = DOCUMENT_GRADER_CHAIN.invoke(
                {"question": state["original_question"], "document": doc.page_content}
            )
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Document grading failed for {doc.metadata.get('id')}: {exc}") from exc

        verdict = "KEEP" if grade.binary_score == "yes" else "DROP"
        print(f"   {doc.metadata.get('id', '?'):>6}  {verdict:5}  ({grade.reasoning})")
        if grade.binary_score == "yes":
            relevant_docs.append(doc)

    web_search_needed = len(relevant_docs) == 0
    if web_search_needed:
        print("   -> no relevant local documents survived grading; will fall back to web search")

    return {"documents": relevant_docs, "web_search_needed": web_search_needed}


def web_search_node(state: GraphState) -> GraphState:
    """Fallback: queries the (mock) web search tool and adopts its results as context."""
    print("[NODE] web_search (fallback)")
    try:
        web_docs = mock_tavily_web_search(state["question"])
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Web search fallback failed: {exc}") from exc

    return {"documents": web_docs, "used_web_search": True}


def generate_node(state: GraphState) -> GraphState:
    """Synthesizes an answer strictly from the verified documents currently in state."""
    _ensure_chains_initialized()
    print("[NODE] generate")
    context = "\n\n".join(
        f"[{doc.metadata.get('id', 'unknown')}] (source: {doc.metadata.get('source', 'unknown')})\n{doc.page_content}"
        for doc in state["documents"]
    )
    try:
        answer = GENERATION_CHAIN.invoke(
            {"question": state["original_question"], "context": context}
        ).strip()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Generation failed: {exc}") from exc

    print(f"   generated {len(answer)} chars")
    return {"generation": answer, "generation_count": state["generation_count"] + 1}


def finalize_best_effort_node(state: GraphState) -> GraphState:
    """
    Reached only when loop guards are exhausted. Wraps whatever we have with an explicit
    caveat rather than silently returning a possibly-ungrounded or off-topic answer.
    """
    print("[NODE] finalize_best_effort (retry budget exhausted)")
    caveat = (
        "\n\n---\n"
        "Note: this answer could not be fully verified against source documents within the "
        "allotted self-correction attempts. Please treat it as provisional and confirm "
        "independently."
    )
    return {"generation": state["generation"] + caveat}


# =============================================================================
# 7. CONDITIONAL EDGE FUNCTIONS (pure routing logic, no state mutation)
# =============================================================================

def decide_to_generate(state: GraphState) -> Literal["web_search", "generate"]:
    """After grading documents: do we have enough verified context, or do we need the web?"""
    return "web_search" if state["web_search_needed"] else "generate"


def grade_generation_v_documents_and_question(
    state: GraphState,
) -> Literal["useful", "not_supported", "not_useful", "max_retries_exceeded"]:
    """
    The core self-correction router, run after every generation:
      1. Is the generation grounded in the documents? (hallucination check)
      2. If grounded, does it actually answer the original question?
    Loop guards prevent infinite regenerate/re-retrieve cycles.
    """
    _ensure_chains_initialized()
    print("[EDGE] grade_generation_v_documents_and_question")

    if state["generation_count"] > MAX_GENERATION_RETRIES:
        print("   -> generation retry budget exhausted")
        return "max_retries_exceeded"

    context = "\n\n".join(doc.page_content for doc in state["documents"])
    try:
        hallucination_grade: GradeHallucination = HALLUCINATION_GRADER_CHAIN.invoke(
            {"documents": context, "generation": state["generation"]}
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Hallucination grading failed: {exc}") from exc

    print(f"   groundedness: {hallucination_grade.binary_score} ({hallucination_grade.reasoning})")

    if hallucination_grade.binary_score == "no":
        return "not_supported"  # -> loop back to generate_node for a fresh attempt

    if state["transform_count"] > MAX_TRANSFORM_RETRIES:
        print("   -> transform/re-retrieve budget exhausted")
        return "max_retries_exceeded"

    try:
        answer_grade: GradeAnswer = ANSWER_GRADER_CHAIN.invoke(
            {"question": state["original_question"], "generation": state["generation"]}
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Answer-quality grading failed: {exc}") from exc

    print(f"   resolves question: {answer_grade.binary_score} ({answer_grade.reasoning})")

    return "useful" if answer_grade.binary_score == "yes" else "not_useful"


# =============================================================================
# 8. GRAPH ASSEMBLY
# =============================================================================

def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("transform_query", transform_query_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade_documents", grade_documents_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("generate", generate_node)
    graph.add_node("finalize_best_effort", finalize_best_effort_node)

    graph.add_edge(START, "transform_query")
    graph.add_edge("transform_query", "retrieve")
    graph.add_edge("retrieve", "grade_documents")

    graph.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {"web_search": "web_search", "generate": "generate"},
    )
    graph.add_edge("web_search", "generate")

    graph.add_conditional_edges(
        "generate",
        grade_generation_v_documents_and_question,
        {
            "useful": END,
            "not_supported": "generate",             # regenerate from the same context
            "not_useful": "transform_query",          # re-formulate the query and re-retrieve
            "max_retries_exceeded": "finalize_best_effort",
        },
    )
    graph.add_edge("finalize_best_effort", END)

    return graph.compile()


# =============================================================================
# 9. EXECUTION HELPERS
# =============================================================================

def run_query(app, question: str) -> None:
    """Invokes the compiled graph on a single question and pretty-prints the trace + result."""
    initial_state: GraphState = {
        "original_question": question,
        "question": question,
        "documents": [],
        "generation": "",
        "web_search_needed": False,
        "used_web_search": False,
        "transform_count": 0,
        "generation_count": 0,
    }

    print("=" * 80)
    print(f"QUERY: {question}")
    print("=" * 80)

    try:
        final_state: GraphState = app.invoke(initial_state)
    except Exception as exc:  # noqa: BLE001 - top-level guard so demo runs don't crash ugly
        print(f"\n[ERROR] Graph execution failed: {exc}")
        return

    print("\n" + "-" * 80)
    print(f"Used web-search fallback : {final_state['used_web_search']}")
    print(f"Query rewrites performed : {final_state['transform_count']}")
    print(f"Generation attempts      : {final_state['generation_count']}")
    print("-" * 80)
    print("FINAL ANSWER:\n")
    print(final_state["generation"])
    print("=" * 80 + "\n")


# =============================================================================
# 10. DEMO ENTRYPOINT
# =============================================================================

if __name__ == "__main__":
    app = build_graph()

    # --- Test 1: expected to SUCCEED via the local vector DB -----------------
    run_query(app, "What's the rate limit for calling the Nimbus API on the free plan?")

    # --- Test 2: expected to FAIL local retrieval and fall back to web search --
    run_query(app, "What is the current weather forecast for Paris tomorrow?")