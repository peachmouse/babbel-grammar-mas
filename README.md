# Spanish Grammar Tutor — Multi-Agent System

A **Supervisor-Worker Multi-Agent System** for teaching Spanish grammar, built with **LangGraph** and **Streamlit**. Demonstrates how orchestration patterns can improve accuracy, reduce hallucinations, and lower LLM costs compared to a single-model approach.

![Graph Architecture](graph.png)

## Architecture

The system uses a **Star Graph (Supervisor-Worker)** topology:

| Component | Model | Role |
|---|---|---|
| **Supervisor** | GPT-4o | Routes queries, synthesizes final responses, recommends exercises |
| **Pedagogical Worker** | GPT-4o-mini | Fetches grammar rules from a structured knowledge base |
| **Context Worker** | GPT-4o-mini | Retrieves learner history to personalize responses |

**Flow:** User query → Supervisor routes → Workers fetch data in sequence → Supervisor synthesizes a grounded, personalized response with a follow-up exercise.

## Features

- **Grounded Responses** — Answers are built from structured grammar data, not generated from scratch
- **Personalized Tutoring** — Acknowledges learner history and adapts encouragement
- **Exercise Recommendations** — Every grammar response includes a practice exercise
- **Observability Sidebar ("Maria View")** — Real-time cost tracking, execution traces, and agent activity
- **Cost Optimization** — Workers use GPT-4o-mini; live comparison shows savings vs. all-GPT-4o baseline

## Grammar Topics

Currently supports two core Spanish grammar topics with mock data:

- **Ser vs Estar** (A2) — Permanent vs temporary states of "to be"
- **Por vs Para** (B1) — Different uses of "for" in Spanish

## Quick Start

### Prerequisites

- Python 3.9+
- An OpenAI API key

### Setup

```bash
# Clone the repository
git clone https://github.com/peachmouse/babbel-grammar-mas.git
cd babbel-grammar-mas

# Install dependencies
pip install -r requirements.txt

# Create .env file with your API key
echo OPENAI_API_KEY=your-key-here > .env

# Run the app
streamlit run app.py
```

## Project Structure

```
├── app.py              # Streamlit UI — chat interface + observability sidebar
├── graph.py            # LangGraph state machine — nodes, edges, routing logic
├── agents.py           # LLM definitions and system prompts
├── tools.py            # Pydantic schemas, mock data, and LangChain tools
├── visualize_graph.py  # Script to generate the architecture diagram
├── graph.mmd           # Mermaid diagram source
├── specification.md    # Full technical specification
└── requirements.txt    # Python dependencies
```

## Tech Stack

- **LangGraph** — Stateful graph orchestration
- **LangChain + OpenAI** — LLM integration
- **Streamlit** — Dual-view frontend
- **Pydantic** — Data validation (simulating MCP schemas)
