"""Streamlit App — Dual-view interface with Learner Chat and Maria View (Observability)."""

import json

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from graph import build_graph

load_dotenv()

# ── Page Config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Spanish Grammar Tutor",
    page_icon="📚",
    layout="wide",
)

# ── Session State Init ────────────────────────────────────────────────────────

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "total_cost" not in st.session_state:
    st.session_state.total_cost = 0.0
if "total_cost_allgpt4o" not in st.session_state:
    st.session_state.total_cost_allgpt4o = 0.0
if "all_traces" not in st.session_state:
    st.session_state.all_traces = []
if "all_cost_logs" not in st.session_state:
    st.session_state.all_cost_logs = []
if "graph" not in st.session_state:
    st.session_state.graph = build_graph()

# ── Sidebar: Maria View ──────────────────────────────────────────────────────

with st.sidebar:
    st.header("🔍 System Internals (Observability)")
    st.caption("The \"Maria View\" — see how the agents collaborate")

    st.subheader("💰 Live Cost Ticker")

    actual_cost = st.session_state.total_cost
    allgpt4o_cost = st.session_state.total_cost_allgpt4o

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Session Cost", f"${actual_cost:.6f}")
    with col2:
        st.metric("If All GPT-4o", f"${allgpt4o_cost:.6f}")

    if allgpt4o_cost > 0:
        savings_pct = max(0, (1 - actual_cost / allgpt4o_cost) * 100)
        st.progress(min(savings_pct / 100, 1.0))
        st.caption(f"**{savings_pct:.1f}% savings** vs. all-GPT-4o baseline")
    else:
        st.progress(0.0)
        st.caption("Send a message to see cost comparison")

    st.divider()
    st.subheader("📋 Execution Trace")

    if st.session_state.all_traces:
        for i, turn_traces in enumerate(st.session_state.all_traces):
            with st.expander(f"Turn {i + 1}", expanded=(i == len(st.session_state.all_traces) - 1)):
                for trace in turn_traces:
                    st.markdown(f"- {trace}")
    else:
        st.caption("No traces yet — start chatting!")

    st.divider()
    st.subheader("📊 Cost Breakdown")

    if st.session_state.all_cost_logs:
        latest_costs = st.session_state.all_cost_logs[-1]
        for entry in latest_costs:
            with st.expander(f"{entry['model']} — ${entry['cost_usd']:.8f}"):
                st.json(entry)
    else:
        st.caption("No cost data yet")

# ── Main Chat Interface ──────────────────────────────────────────────────────

st.title("🇪🇸 Spanish Grammar Tutor")
st.caption("Ask me anything about Spanish grammar — powered by a multi-agent system")

# Render chat history
for entry in st.session_state.chat_history:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])

        # Render exercise card if present
        if entry.get("exercise"):
            ex = entry["exercise"]
            st.info(
                f"**📝 Practice Exercise**\n\n"
                f"**Topic:** {ex.get('topic', 'N/A')}\n\n"
                f"**Why:** {ex.get('reason', 'N/A')}\n\n"
                f"*Exercise ID: {ex.get('id', 'N/A')}*"
            )

# Chat input
if user_input := st.chat_input("Ask about Spanish grammar..."):
    # Display user message
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Run the graph
    with st.chat_message("assistant"):
        with st.spinner("Agents are working..."):
            result = st.session_state.graph.invoke({
                "messages": [HumanMessage(content=user_input)],
                "next_step": "",
                "final_answer": "",
                "trace": [],
                "cost_log": [],
            })

            # Extract final answer
            final_answer = result.get("final_answer", "")
            if not final_answer:
                # Fallback: grab the last AI message
                for msg in reversed(result["messages"]):
                    if isinstance(msg, AIMessage) and msg.content:
                        final_answer = msg.content
                        break

            # Get exercise data directly from state
            exercise_data = result.get("exercise_data")

            st.markdown(final_answer)

            if exercise_data:
                st.info(
                    f"**📝 Practice Exercise**\n\n"
                    f"**Topic:** {exercise_data.get('topic', 'N/A')}\n\n"
                    f"**Why:** {exercise_data.get('reason', 'N/A')}\n\n"
                    f"*Exercise ID: {exercise_data.get('id', 'N/A')}*"
                )

    # Store in history
    st.session_state.chat_history.append({
        "role": "assistant",
        "content": final_answer,
        "exercise": exercise_data,
    })

    # Update observability data
    traces = []
    for msg in result.get("trace", []):
        if hasattr(msg, "content"):
            traces.append(msg.content)
    st.session_state.all_traces.append(traces)

    cost_log = result.get("cost_log", [])
    st.session_state.all_cost_logs.append(cost_log)

    # Update cumulative costs
    PRICING_GPT4O = {"input": 2.50, "output": 10.00}

    for entry in cost_log:
        st.session_state.total_cost += entry["cost_usd"]
        # Compute what it WOULD have cost on gpt-4o
        hypothetical = (
            entry["input_tokens"] * PRICING_GPT4O["input"]
            + entry["output_tokens"] * PRICING_GPT4O["output"]
        ) / 1_000_000
        st.session_state.total_cost_allgpt4o += hypothetical

    st.rerun()
