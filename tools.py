"""Data Layer — Pydantic schemas and LangChain tools with hardcoded mock data."""

from pydantic import BaseModel
from langchain_core.tools import tool


# ── Pydantic Schemas ──────────────────────────────────────────────────────────

class GrammarRule(BaseModel):
    topic: str
    explanation: str
    examples: list[str]
    cefr_level: str


class UserHistory(BaseModel):
    user_id: str
    failed_topics: list[str]
    current_level: str


class ExerciseRecommendation(BaseModel):
    id: str
    topic: str
    reason: str


# ── Mock Data ─────────────────────────────────────────────────────────────────

GRAMMAR_DB: dict[str, GrammarRule] = {
    "ser vs estar": GrammarRule(
        topic="Ser vs Estar",
        explanation=(
            "Both 'ser' and 'estar' mean 'to be', but they are used in different contexts.\n"
            "• SER is used for permanent or inherent qualities: identity, origin, profession, "
            "characteristics, time, and dates.\n"
            "• ESTAR is used for temporary states or conditions: emotions, locations, health, "
            "and ongoing actions (with gerund)."
        ),
        examples=[
            "Yo soy estudiante. (I am a student — identity, use SER)",
            "Ella es de México. (She is from Mexico — origin, use SER)",
            "Él está cansado. (He is tired — temporary state, use ESTAR)",
            "Nosotros estamos en la biblioteca. (We are in the library — location, use ESTAR)",
        ],
        cefr_level="A2",
    ),
    "por vs para": GrammarRule(
        topic="Por vs Para",
        explanation=(
            "Both 'por' and 'para' can translate to 'for' in English, but serve different purposes.\n"
            "• POR expresses: cause/reason ('because of'), duration ('for two hours'), exchange "
            "('thanks for'), movement through a place ('through the park').\n"
            "• PARA expresses: purpose/goal ('in order to'), destination ('headed for Madrid'), "
            "recipient ('this is for you'), deadlines ('for Monday')."
        ),
        examples=[
            "Estudio por la mañana. (I study in the morning — time of day, use POR)",
            "Gracias por tu ayuda. (Thanks for your help — cause, use POR)",
            "Este regalo es para ti. (This gift is for you — recipient, use PARA)",
            "Salimos para Madrid mañana. (We leave for Madrid tomorrow — destination, use PARA)",
        ],
        cefr_level="B1",
    ),
}

USER_DB: dict[str, UserHistory] = {
    "user_123": UserHistory(
        user_id="user_123",
        failed_topics=["ser vs estar", "ser vs estar", "ser vs estar"],
        current_level="A2",
    ),
}

EXERCISE_BANK: dict[str, list[dict]] = {
    "ser vs estar": [
        {
            "id": "ex_ser_estar_01",
            "prompt": "Fill in the blank: 'Mi hermana ___ doctora.'",
            "answer": "es (SER — profession/identity)",
        },
        {
            "id": "ex_ser_estar_02",
            "prompt": "Fill in the blank: 'El café ___ caliente.'",
            "answer": "está (ESTAR — temporary state)",
        },
    ],
    "por vs para": [
        {
            "id": "ex_por_para_01",
            "prompt": "Fill in the blank: 'Compré flores ___ mi madre.'",
            "answer": "para (PARA — recipient)",
        },
        {
            "id": "ex_por_para_02",
            "prompt": "Fill in the blank: 'Caminamos ___ el parque.'",
            "answer": "por (POR — movement through a place)",
        },
    ],
}


# ── LangChain Tools ───────────────────────────────────────────────────────────

@tool
def fetch_grammar_rule(topic: str) -> str:
    """Fetch the grammar rule for a given topic from the knowledge base.

    Args:
        topic: The grammar topic to look up (e.g. 'ser vs estar', 'por vs para').
    """
    key = topic.lower().strip()
    rule = GRAMMAR_DB.get(key)
    if rule:
        return rule.model_dump_json(indent=2)
    return f'{{"error": "No rule found for topic: {topic}"}}'


@tool
def fetch_user_history(user_id: str) -> str:
    """Fetch a learner's history including failed topics and current level.

    Args:
        user_id: The unique identifier for the learner (e.g. 'user_123').
    """
    user = USER_DB.get(user_id)
    if user:
        return user.model_dump_json(indent=2)
    return f'{{"error": "No history found for user: {user_id}"}}'


@tool
def recommend_exercise(topic: str, outcome: str) -> str:
    """Recommend a follow-up exercise based on the topic and learning outcome.

    Args:
        topic: The grammar topic for the exercise (e.g. 'ser vs estar').
        outcome: A short description of why this exercise is recommended.
    """
    key = topic.lower().strip()
    exercises = EXERCISE_BANK.get(key, [])
    if exercises:
        ex = exercises[0]
        rec = ExerciseRecommendation(id=ex["id"], topic=topic, reason=outcome)
        return rec.model_dump_json(indent=2)
    return f'{{"error": "No exercises available for topic: {topic}"}}'
