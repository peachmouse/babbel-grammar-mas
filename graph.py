"""LangGraph Orchestration — State definition, node functions, and graph wiring."""

from __future__ import annotations

import json
import operator
from typing import Annotated, Literal, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import MessagesState, add_messages

from agents import (
    CONTEXT_WORKER_PROMPT,
    PEDAGOGICAL_WORKER_PROMPT,
    SUPERVISOR_PROMPT,
    get_context_worker,
    get_pedagogical_worker,
    get_supervisor,
    get_supervisor_router,
)
from tools import fetch_grammar_rule, fetch_user_history, recommend_exercise


# ── State ─────────────────────────────────────────────────────────────────────

class AgentState(MessagesState):
    next_step: str
    final_answer: str
    exercise_data: Optional[dict]
    # Observability traces for the UI
    trace: Annotated[list, add_messages]
    cost_log: Annotated[list, operator.add]


# ── Helpers ───────────────────────────────────────────────────────────────────

TOOL_MAP = {
    "fetch_grammar_rule": fetch_grammar_rule,
    "fetch_user_history": fetch_user_history,
    "recommend_exercise": recommend_exercise,
}

# Pricing per 1M tokens (USD) — used for cost estimation
PRICING = {
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
}


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token."""
    return max(1, len(text) // 4)


def _log_cost(model: str, input_text: str, output_text: str) -> dict:
    """Compute estimated cost for a single LLM call."""
    input_tokens = _estimate_tokens(input_text)
    output_tokens = _estimate_tokens(output_text)
    pricing = PRICING[model]
    cost = (input_tokens * pricing["input"] + output_tokens * pricing["output"]) / 1_000_000
    return {
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": round(cost, 8),
    }


def _execute_tool_calls(ai_message: AIMessage) -> list:
    """Run any tool calls present in an AI message and return ToolMessages."""
    tool_messages = []
    for tc in ai_message.tool_calls:
        func = TOOL_MAP.get(tc["name"])
        if func:
            result = func.invoke(tc["args"])
        else:
            result = json.dumps({"error": f"Unknown tool: {tc['name']}"})
        tool_messages.append(
            ToolMessage(content=str(result), tool_call_id=tc["id"])
        )
    return tool_messages


def _get_user_messages(state: AgentState) -> list:
    """Extract only HumanMessages from state — workers don't need supervisor chatter."""
    return [m for m in state["messages"] if isinstance(m, HumanMessage)]


def _get_text_content(messages: list) -> str:
    """Join all text content from a list of messages for token estimation."""
    parts = []
    for m in messages:
        if hasattr(m, "content") and isinstance(m.content, str):
            parts.append(m.content)
    return " ".join(parts)


def _clean_messages_for_llm(messages: list) -> list:
    """Ensure every AI message with tool_calls is followed by matching ToolMessages.
    Strips orphaned AI messages with tool_calls that have no responses."""
    cleaned = []
    i = 0
    while i < len(messages):
        msg = messages[i]
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            needed_ids = {tc["id"] for tc in msg.tool_calls}
            tool_msgs = []
            j = i + 1
            while j < len(messages) and isinstance(messages[j], ToolMessage):
                tool_msgs.append(messages[j])
                j += 1
            found_ids = {tm.tool_call_id for tm in tool_msgs}
            if needed_ids <= found_ids:
                cleaned.append(msg)
                cleaned.extend(tool_msgs)
                i = j
            else:
                if msg.content:
                    cleaned.append(AIMessage(content=msg.content))
                i = j
        else:
            cleaned.append(msg)
            i += 1
    return cleaned


# ── Node Functions ────────────────────────────────────────────────────────────

def supervisor_router(state: AgentState) -> dict:
    """First pass: Supervisor decides whether to delegate or respond directly."""
    llm = get_supervisor_router()
    messages = [SystemMessage(content=SUPERVISOR_PROMPT)] + state["messages"]

    input_text = _get_text_content(messages)
    response = llm.invoke(messages)
    output_text = response.content if isinstance(response.content, str) else ""

    cost_entry = _log_cost("gpt-4o", input_text, output_text)

    # Check the original user query for grammar keywords
    last_user_msg = ""
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            last_user_msg = m.content.lower()
            break

    content_lower = output_text.lower()
    needs_workers = any(
        kw in content_lower
        for kw in ["grammar", "rule", "fetch", "worker", "delegate", "let me check", "look up", "let me"]
    )
    grammar_query = any(
        kw in last_user_msg
        for kw in [
            "ser", "estar", "por", "para", "grammar", "rule", "conjugat",
            "tense", "verb", "difference between", "when do i use", "how do i use",
            "explain", "help me with",
        ]
    )

    if grammar_query or needs_workers:
        next_step = "pedagogical_worker"
        trace_msg = "Supervisor: Routing to workers (grammar question detected)"
    else:
        next_step = "final_synthesis"
        trace_msg = "Supervisor: Responding directly (simple query)"

    return {
        "messages": [response],
        "next_step": next_step,
        "trace": [AIMessage(content=trace_msg, name="trace")],
        "cost_log": [cost_entry],
    }


def pedagogical_worker(state: AgentState) -> dict:
    """Fetch the grammar rule for the topic in the user's question."""
    llm = get_pedagogical_worker()
    messages = [SystemMessage(content=PEDAGOGICAL_WORKER_PROMPT)] + _get_user_messages(state)

    input_text = _get_text_content(messages)
    response = llm.invoke(messages)
    output_text = response.content if isinstance(response.content, str) else ""

    cost_entry = _log_cost("gpt-4o-mini", input_text, output_text)

    all_messages = [response]
    tool_results = []

    if response.tool_calls:
        tool_messages = _execute_tool_calls(response)
        all_messages.extend(tool_messages)
        tool_results = [tm.content for tm in tool_messages]

    trace_msg = "PedagogicalWorker: Fetched grammar data" if tool_results else "PedagogicalWorker: no tool call"

    return {
        "messages": all_messages,
        "next_step": "context_worker",
        "trace": [AIMessage(content=trace_msg, name="trace")],
        "cost_log": [cost_entry],
    }


def context_worker(state: AgentState) -> dict:
    """Fetch the user's learning history."""
    llm = get_context_worker()
    messages = [SystemMessage(content=CONTEXT_WORKER_PROMPT)] + _get_user_messages(state)

    input_text = _get_text_content(messages)
    response = llm.invoke(messages)
    output_text = response.content if isinstance(response.content, str) else ""

    cost_entry = _log_cost("gpt-4o-mini", input_text, output_text)

    all_messages = [response]
    tool_results = []

    if response.tool_calls:
        tool_messages = _execute_tool_calls(response)
        all_messages.extend(tool_messages)
        tool_results = [tm.content for tm in tool_messages]

    trace_msg = "ContextWorker: Fetched user history" if tool_results else "ContextWorker: no tool call"

    return {
        "messages": all_messages,
        "next_step": "final_synthesis",
        "trace": [AIMessage(content=trace_msg, name="trace")],
        "cost_log": [cost_entry],
    }


def final_synthesis(state: AgentState) -> dict:
    """Supervisor synthesizes worker outputs into the final learner response."""
    llm = get_supervisor()

    synthesis_instruction = SystemMessage(
        content=(
            "You now have all the data from your workers. Synthesize a final, helpful "
            "response for the learner. Include:\n"
            "1. A clear explanation of the grammar rule.\n"
            "2. Acknowledgment of the user's history if relevant.\n"
            "3. Encouragement.\n"
            "4. You MUST call the recommend_exercise tool to suggest a follow-up exercise.\n"
            "Keep it conversational and warm."
        )
    )

    clean_msgs = _clean_messages_for_llm(state["messages"])
    messages = [SystemMessage(content=SUPERVISOR_PROMPT)] + clean_msgs + [synthesis_instruction]

    input_text = _get_text_content(messages)
    response = llm.invoke(messages)
    output_text = response.content if isinstance(response.content, str) else ""

    cost_entries = [_log_cost("gpt-4o", input_text, output_text)]

    all_messages = [response]
    exercise_data = None

    if response.tool_calls:
        tool_messages = _execute_tool_calls(response)
        all_messages.extend(tool_messages)
        for tm in tool_messages:
            try:
                parsed = json.loads(tm.content)
                if isinstance(parsed, dict) and "id" in parsed and "topic" in parsed:
                    exercise_data = parsed
            except (json.JSONDecodeError, TypeError):
                pass

        # One more LLM pass to produce the final text after tool results
        followup_messages = messages + all_messages
        final_response = llm.invoke(followup_messages)
        final_text = final_response.content if isinstance(final_response.content, str) else ""
        all_messages.append(final_response)
        cost_entries.append(_log_cost("gpt-4o", input_text, final_text))
    else:
        final_text = output_text

    # Fallback: if the LLM didn't call recommend_exercise, do it manually
    if exercise_data is None:
        last_user_msg = ""
        for m in reversed(state["messages"]):
            if isinstance(m, HumanMessage):
                last_user_msg = m.content.lower()
                break

        topic = "ser vs estar"
        if "por" in last_user_msg or "para" in last_user_msg:
            topic = "por vs para"

        raw = recommend_exercise.invoke({"topic": topic, "outcome": "Reinforce understanding through practice"})
        try:
            exercise_data = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            exercise_data = None

    trace_msg = "Supervisor: Final synthesis complete (exercise: {})".format("yes" if exercise_data else "no")

    return {
        "messages": all_messages,
        "final_answer": final_text,
        "exercise_data": exercise_data,
        "next_step": "end",
        "trace": [AIMessage(content=trace_msg, name="trace")],
        "cost_log": cost_entries,
    }


# ── Router ────────────────────────────────────────────────────────────────────

def route_after_supervisor(state: AgentState) -> Literal["pedagogical_worker", "final_synthesis"]:
    """Conditional edge: decide whether to call workers or go straight to synthesis."""
    if state.get("next_step") == "pedagogical_worker":
        return "pedagogical_worker"
    return "final_synthesis"


# ── Graph Construction ────────────────────────────────────────────────────────

def build_graph():
    """Build and compile the LangGraph state graph."""
    graph = StateGraph(AgentState)

    graph.add_node("supervisor_router", supervisor_router)
    graph.add_node("pedagogical_worker", pedagogical_worker)
    graph.add_node("context_worker", context_worker)
    graph.add_node("final_synthesis", final_synthesis)

    graph.set_entry_point("supervisor_router")

    graph.add_conditional_edges(
        "supervisor_router",
        route_after_supervisor,
        {
            "pedagogical_worker": "pedagogical_worker",
            "final_synthesis": "final_synthesis",
        },
    )

    graph.add_edge("pedagogical_worker", "context_worker")
    graph.add_edge("context_worker", "final_synthesis")
    graph.add_edge("final_synthesis", END)

    return graph.compile()
