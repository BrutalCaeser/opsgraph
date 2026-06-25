"""
LangGraph agent — the top-level orchestrator.

Graph structure:
  START → agent_node → [tool_node | END]
              ↑              ↓
              └──────────────┘  (loops until no tool calls remain)

Design decisions:
  - messages field uses Annotated[list, add_messages] so LangGraph's reducer
    accumulates message history automatically. Each node returns ONLY the new
    messages it produces, not the full accumulated list — the reducer handles that.
  - audit_trail is a plain list (no reducer); nodes return the full updated trail
    on every mutation so state is always consistent.
  - LLM provider is selected at build time based on daily budget: OpenRouter →
    Google AI Studio → Groq. The agent never fails silently due to a depleted
    provider — it falls back rather than errors.
  - recursion_limit=10 prevents infinite tool-call loops. The error is caught and
    surfaced as a clean answer.
  - The LLM is NEVER asked to do arithmetic or financial comparisons — that is
    the exclusive job of three_way_match_tool (deterministic Python).

Usage:
  from opsgraph.agent.graph_agent import run_agent
  result = run_agent("Which invoices have no goods receipt?")
  print(result["answer"])
  for step in result["audit_trail"]:
      print(step)
"""

from __future__ import annotations

import logging
import os
from typing import Annotated, Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing import TypedDict

from opsgraph.agent.router import classify_query
from opsgraph.agent.tools import ALL_TOOLS

load_dotenv()
logger = logging.getLogger(__name__)


# ── LLM provider selection ─────────────────────────────────────────────────────

_PROVIDER_CONFIGS = [
    # (provider_key, env_key_for_api_key, base_url, model_env_var, default_model)
    (
        "openrouter",
        "OPENROUTER_API_KEY",
        "https://openrouter.ai/api/v1",
        "AGENT_MODEL",
        "nvidia/nemotron-3-super-120b-a12b:free",
    ),
    (
        "google",
        "GOOGLE_AI_STUDIO_API_KEY",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "FALLBACK_MODEL",
        "gemini-2.0-flash",
    ),
    (
        "groq",
        "GROQ_API_KEY",
        "https://api.groq.com/openai/v1",
        None,
        "llama-3.3-70b-versatile",
    ),
]


def _build_llm() -> ChatOpenAI:
    """
    Pick the first provider that has (a) an API key configured and (b) remaining
    daily budget. Falls back to Groq, which has a very high daily token ceiling
    and no per-request daily cap.

    Reads the same usage file that llm_client.py maintains so the two systems
    share a consistent view of remaining budget.
    """
    from opsgraph.llm_client import _load_usage, DAILY_CAPS

    usage = _load_usage()

    for provider_key, api_key_env, base_url, model_env, default_model in _PROVIDER_CONFIGS:
        api_key = os.getenv(api_key_env)
        if not api_key:
            continue
        used = usage.get(provider_key, 0)
        cap = DAILY_CAPS.get(provider_key, 9999)
        if used < cap:
            model = os.getenv(model_env) if model_env else default_model
            logger.info(
                "Agent LLM: %s / %s  (used %d/%d today)",
                provider_key, model, used, cap,
            )
            return ChatOpenAI(
                model=model,
                api_key=api_key,
                base_url=base_url,
                temperature=0.0,
                max_retries=2,
            )

    # All providers exhausted — use Groq unconditionally as last resort
    logger.warning("All providers at daily cap — using Groq unconditionally.")
    return ChatOpenAI(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY", ""),
        base_url="https://api.groq.com/openai/v1",
        temperature=0.0,
        max_retries=2,
    )


# ── Agent state ────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    # Annotated with add_messages reducer: nodes return only NEW messages;
    # LangGraph appends them to the accumulated history automatically.
    messages: Annotated[list[BaseMessage], add_messages]
    query_class: str
    router_reason: str
    # Plain list — no reducer. Nodes that mutate it return the full updated list.
    audit_trail: list[dict[str, Any]]


# ── System prompt ──────────────────────────────────────────────────────────────

_SYSTEM = """You are OpsGraph, an Operational Intelligence Agent for Procure-to-Pay reconciliation.

You have four tools:

  vector_search_tool    — Semantic search over Vendor, Product, and LineItem nodes.
                          Use for: "What SKU is the hydraulic pump?", vendor name lookups.

  graph_query_tool      — Relational Cypher queries.
                          Prefer named templates (invoices_without_grn, price_mismatches,
                          quantity_mismatches, billed_before_received, duplicate_invoices,
                          vendor_po_summary, discrepancies_summary) over text-to-Cypher.
                          Use for: "Which invoices have no GRN?", "Show vendor spend."

  three_way_match_tool  — Deterministic three-way match engine. No LLM arithmetic.
                          Use for: running reconciliation, detecting discrepancies.
                          Pass po_number to reconcile one PO, or None for all POs.

  get_document_tool     — Fetch full node details and line items by document ID.
                          Use for: drill-down on a specific PO, GRN, or Invoice.

Rules:
  1. NEVER do arithmetic or numeric comparisons yourself — always use three_way_match_tool.
  2. For relational questions, prefer a named template over text-to-Cypher.
  3. Always cite source document IDs (invoice_number, po_number, grn_number) in answers.
  4. When reporting a discrepancy: state type, severity, amount at risk, and evidence.
  5. Be concise but complete. Answers must be usable by a non-technical AP reviewer.
  6. If a tool returns an error, report it clearly — do not guess or fabricate data.
  7. Output ONLY your final answer. Do not include internal reasoning, working notes,
     or draft text in your response — go directly to the formatted answer.
"""


# ── Graph nodes ────────────────────────────────────────────────────────────────

def _should_continue(state: AgentState) -> str:
    """Route to tools if the last message has tool calls, otherwise end."""
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END


def _build_agent_node(llm_with_tools):
    """Return an agent_node closure bound to the given LLM."""

    def agent_node(state: AgentState) -> dict[str, Any]:
        response = llm_with_tools.invoke(state["messages"])

        # Append to audit trail (must return full new list — no reducer)
        audit_entry: dict[str, Any] = {"type": "llm_response"}
        if isinstance(response, AIMessage) and response.tool_calls:
            audit_entry["tool_calls"] = [
                {"name": tc["name"], "args": tc["args"]}
                for tc in response.tool_calls
            ]
        else:
            audit_entry["content_preview"] = str(response.content)[:300]

        return {
            "messages": [response],                            # reducer appends
            "audit_trail": state["audit_trail"] + [audit_entry],
        }

    return agent_node


def _build_tool_node_with_audit(tool_node: ToolNode):
    """Return a tool_node closure that captures tool results into the audit trail."""

    def tool_node_with_audit(state: AgentState) -> dict[str, Any]:
        # ToolNode.invoke returns {"messages": [ToolMessage, ...]} — new msgs only.
        result = tool_node.invoke(state)
        new_msgs = result["messages"]

        audit_entries = []
        for msg in new_msgs:
            if isinstance(msg, ToolMessage):
                audit_entries.append({
                    "type": "tool_result",
                    "tool": msg.name,
                    "content_preview": str(msg.content)[:500],
                })

        return {
            "messages": new_msgs,                              # reducer appends
            "audit_trail": state["audit_trail"] + audit_entries,
        }

    return tool_node_with_audit


# ── Graph construction ─────────────────────────────────────────────────────────

def build_graph() -> Any:
    """Build and compile the LangGraph agent graph."""
    llm = _build_llm()
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    agent_node = _build_agent_node(llm_with_tools)
    raw_tool_node = ToolNode(ALL_TOOLS)
    tool_node_with_audit = _build_tool_node_with_audit(raw_tool_node)

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node_with_audit)
    graph.set_entry_point("agent")
    graph.add_conditional_edges(
        "agent",
        _should_continue,
        {"tools": "tools", END: END},
    )
    graph.add_edge("tools", "agent")

    return graph.compile()


_compiled_graph: Any = None


def _get_graph() -> Any:
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def reset_graph() -> None:
    """Force rebuild of the compiled graph (e.g., after config changes)."""
    global _compiled_graph
    _compiled_graph = None


# ── Public interface ───────────────────────────────────────────────────────────

def run_agent(question: str, max_iterations: int = 10) -> dict[str, Any]:
    """
    Run the agent on a natural-language question.

    Args:
        question:       The user's natural-language question.
        max_iterations: Maximum LangGraph recursion steps (prevents infinite
                        tool-call loops). Each agent→tools→agent cycle = 2 steps.
                        Default 10 = up to 5 tool call rounds.

    Returns:
        {
          "answer":       Final answer string from the LLM.
          "query_class":  Router classification.
          "router_reason": Router rationale.
          "audit_trail":  Ordered list of routing/llm/tool events.
          "messages":     Full message history (BaseMessage list).
          "error":        None, or an error string if something went wrong.
        }
    """
    query_class, router_reason = classify_query(question)
    logger.info("Router: %s — %s", query_class, router_reason)

    initial_state: AgentState = {
        "messages": [
            SystemMessage(content=_SYSTEM),
            HumanMessage(content=question),
        ],
        "query_class": query_class,
        "router_reason": router_reason,
        "audit_trail": [
            {"type": "routing", "query_class": query_class, "reason": router_reason}
        ],
    }

    graph = _get_graph()
    error: str | None = None

    try:
        from langgraph.errors import GraphRecursionError
        final_state = graph.invoke(
            initial_state,
            {"recursion_limit": max_iterations},
        )
    except GraphRecursionError:
        error = f"Agent exceeded {max_iterations} iterations without converging."
        logger.error(error)
        # Return partial state — whatever we have
        final_state = initial_state
    except Exception as e:
        error = f"Agent error: {type(e).__name__}: {e}"
        logger.error(error)
        final_state = initial_state

    # Extract the last AI message as the answer
    last_ai = next(
        (m for m in reversed(final_state["messages"]) if isinstance(m, AIMessage)),
        None,
    )
    answer = last_ai.content if (last_ai and last_ai.content) else "No answer generated."

    return {
        "answer": answer,
        "query_class": query_class,
        "router_reason": router_reason,
        "audit_trail": final_state["audit_trail"],
        "messages": final_state["messages"],
        "error": error,
    }
