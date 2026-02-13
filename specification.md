Here is the complete **Technical Specification** formatted as a Markdown file. You can save this as `SPEC.md` and feed it directly into Claude Code, Cursor, or any other AI coding assistant.

It contains all the architectural decisions, data structures, and "vibe" instructions we discussed.

```markdown
# Technical Specification: Scalable Multi-Agent Grammar Tutor

## 1. Project Overview
**Goal:** Rebuild a legacy "ReAct" grammar chatbot into a robust **Supervisor-Worker Multi-Agent System** using **LangGraph**. The system must demonstrate "Orchestration" over "Generation" to solve for latency, accuracy, and unit economics.

**Core Narrative:** Moving from a single, hallucination-prone model to a specialized team of agents (Supervisor, Pedagogical Worker, Context Worker) that access a "Golden Source" of data.

**Key Deliverable:** A Streamlit application with two distinct views:
1.  **Learner View:** A clean chat interface for the user.
2.  **"Maria View" (Observability):** A sidebar that exposes the system's reasoning, routing decisions, and real-time cost savings to stakeholders.

---

## 2. Tech Stack
* **Language:** Python 3.10+
* **Orchestration:** LangGraph (Stateful, cyclic graph).
* **LLMs:** LangChain + OpenAI (`gpt-4o` for Supervisor, `gpt-4o-mini` for Workers).
* **Frontend:** Streamlit.
* **Data Validation:** Pydantic (simulating MCP schemas).

---

## 3. System Architecture (Star Graph Topology)
The system follows a **Supervisor-Worker** pattern.
* **The Hub (Supervisor):** Receives user input, plans the strategy, delegates to workers in parallel, and synthesizes the final answer.
* **The Spokes (Workers):** Specialized agents that execute specific tasks (Retrieval, Logic) and return structured data to the Supervisor.

### 3.1 File Structure
```text
project_root/
├── .env                # OpenAI API Key
├── requirements.txt    # Dependencies
├── tools.py            # Mock Data Layer (MCP Simulation)
├── agents.py           # LLM Definitions & System Prompts
├── graph.py            # LangGraph State & Orchestration Logic
└── app.py              # Streamlit UI & "Maria View"

```

---

## 4. Component Specifications

### 4.1 Data Layer (`tools.py`)

**Role:** Simulate a robust backend without needing a real database. Use Pydantic to enforce schemas (mimicking the Model Context Protocol).

**Data Schemas:**

* `GrammarRule`: `topic`, `explanation`, `examples`, `cefr_level`
* `UserHistory`: `user_id`, `failed_topics`, `current_level`
* `ExerciseRecommendation`: `id`, `topic`, `reason`

**Mock Data:**

* **Grammar DB:** Hardcoded rules for "Ser vs Estar" (Identity vs Location) and "Por vs Para" (Cause vs Destination).
* **User DB:** Hardcoded history for `user_123` showing repeated failures in "Ser vs Estar".

**Tools (@tool decorators):**

1. `fetch_grammar_rule(topic: str)`: Returns JSON string of the rule.
2. `fetch_user_history(user_id: str)`: Returns JSON string of user stats.
3. `recommend_exercise(topic: str, outcome: str)`: Generates a follow-up task.

---

### 4.2 The "Brains" (`agents.py`)

**Role:** Define the personas and assign the correct models for unit economics.

**1. The Supervisor (`gpt-4o`)**

* **System Prompt:** You are the Head Tutor. You do not answer questions directly unless they are trivial greetings. Your job is to:
1. Analyze the user's query.
2. Delegate to `PedagogicalWorker` for rules.
3. Delegate to `ContextWorker` for user history.
4. Synthesize their outputs into a helpful, empathetic response.
5. Always end with a call to `recommend_exercise`.


* **Output:** It produces the final text response seen by the user.

**2. The Pedagogical Worker (`gpt-4o-mini`)**

* **System Prompt:** You are a strict academic librarian. Your ONLY job is to fetch the correct grammar rule using the tool. Do not add fluff.
* **Tools:** `fetch_grammar_rule`

**3. The Context Worker (`gpt-4o-mini`)**

* **System Prompt:** You are a data analyst. Check the user's history to see if they have struggled with this concept before.
* **Tools:** `fetch_user_history`

---

### 4.3 The "Nervous System" (`graph.py`)

**Role:** Wiring the LangGraph nodes and edges.

**State Definition (`AgentState`):**

* Inherits from `MessagesState`.
* Adds `next_step`: To track routing.
* Adds `final_answer`: To store the synthesized response.

**Graph Workflow:**

1. **Start** -> `Supervisor`
2. **Condition:**
* If query needs data -> Route to `PedagogicalWorker` AND `ContextWorker` (Parallel execution ideally, or sequential for simplicity in v1).
* If query is simple (e.g., "Hello") -> Respond directly.


3. **Workers** -> Return to `Supervisor`
4. **Supervisor** -> Synthesizes -> **End**

---

### 4.4 The User Experience (`app.py`)

**Role:** A dual-view interface to satisfy both Learner and Stakeholder needs.

**View 1: Main Chat (Center Column)**

* Standard chat interface (`st.chat_message`).
* **Delight Feature:** When the agent recommends an exercise, render it as a distinct UI card/widget, not just text.

**View 2: The "Maria View" (Sidebar)**

* **Title:** "System Internals (Observability)"
* **Section 1: Live Cost Ticker:**
* Display "Session Cost".
* Show a comparison: "Supervisor (GPT-4o) vs Workers (Mini)".
* *Visual:* A progress bar showing "Savings vs. All-GPT-4o".


* **Section 2: Execution Trace:**
* Use `st.expander` to show the raw JSON returned by the tools (Proof of Grounding).
* Show which agent is currently active.



---

## 5. Implementation Constraints & "Vibe"

* **Latency:** The demo must feel snappy. Use `stream=True` where possible in the UI.
* **Hardcoding:** It is acceptable to hardcode the `user_id` to "user_123" for the demo context.
* **Error Handling:** If a tool returns "Not Found," the Supervisor should gracefully handle it, not crash.
* **Observability:** The sidebar is the most important part of the demo for the interview. It must clearly visualize the "Supervisor -> Worker" handoff.

```

```