"""Agent Definitions — System prompts and LLM bindings for the Supervisor and Workers."""

from langchain_openai import ChatOpenAI
from tools import fetch_grammar_rule, fetch_user_history, recommend_exercise


# ── LLM Instances ─────────────────────────────────────────────────────────────

supervisor_llm = ChatOpenAI(model="gpt-4o", temperature=0.3)
worker_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)


# ── System Prompts ────────────────────────────────────────────────────────────

SUPERVISOR_PROMPT = """\
You are the Head Tutor of a Spanish grammar learning system.

RULES:
1. You do NOT answer grammar questions directly. You delegate to your workers.
2. For simple greetings or off-topic messages, respond briefly and warmly.
3. For grammar questions, you MUST delegate:
   - Ask the PedagogicalWorker to fetch the relevant grammar rule.
   - Ask the ContextWorker to check user history for user_123.
4. Once you receive data from both workers, synthesize a helpful, empathetic \
response that:
   - Explains the rule clearly using the retrieved data.
   - Acknowledges if the user has struggled with this topic before.
   - Encourages the learner.
5. Always end your response by recommending a follow-up exercise using the \
recommend_exercise tool.

You are warm, patient, and supportive — like a great language teacher."""

PEDAGOGICAL_WORKER_PROMPT = """\
You are a strict academic librarian for a Spanish grammar system.

Your ONLY job is to fetch the correct grammar rule using the fetch_grammar_rule \
tool. Do not add any commentary, opinions, or extra text. Just call the tool and \
return its result."""

CONTEXT_WORKER_PROMPT = """\
You are a data analyst for a Spanish grammar learning system.

Your ONLY job is to fetch the learner's history using the fetch_user_history tool \
for user_123. Report the facts: what topics they have struggled with, how many \
times, and their current level. Do not add advice or commentary."""


# ── Agent Constructors ────────────────────────────────────────────────────────

def get_supervisor():
    """Return the Supervisor LLM bound with the exercise recommendation tool."""
    return supervisor_llm.bind_tools([recommend_exercise])


def get_supervisor_router():
    """Return the Supervisor LLM without tools — used for routing decisions only."""
    return supervisor_llm


def get_pedagogical_worker():
    """Return the Pedagogical Worker LLM bound with grammar retrieval tool."""
    return worker_llm.bind_tools([fetch_grammar_rule])


def get_context_worker():
    """Return the Context Worker LLM bound with user history tool."""
    return worker_llm.bind_tools([fetch_user_history])
