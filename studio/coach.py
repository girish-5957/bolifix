"""Read-only playbook retrieval. Never send caller words, recordings or keys to an LLM."""

import json
import os
import sqlite3
from functools import lru_cache
from typing import TypedDict

import requests
import sqlite_vec
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from sklearn.feature_extraction.text import TfidfVectorizer

CARDS = {
    "quantity": (
        "Quantity · संख्या",
        "Numbers, amounts and quantities such as five versus fifteen need a single final value. Reject compound replies and ask the speaker to verify the proposed number.",
        "studio/policy.py",
    ),
    "person": (
        "Names & places",
        "For a name or recipient mismatch, ask for spelling. Never replace a name using nearest-neighbour similarity.",
        "studio/policy.py",
    ),
    "action": (
        "Action & negation",
        "A negative or correction can reverse an instruction. Repeat the action and what must not happen. Escalate unresolved instructions.",
        "studio/policy.py",
    ),
    "privacy": (
        "Consent & review",
        "Processing audio grants no retention or training rights. Collect separate consent. Two reviewers must independently agree on verbatim words and error category.",
        "studio/vault.py",
    ),
    "training": (
        "Learning from errors",
        "Logistic regression learns a score from acoustic and transcript features. Keep speakers disjoint, select a threshold on validation data, then measure misses and interruptions on test data.",
        "studio/detector.py",
    ),
    "safety": (
        "Guardrails",
        "Do not request secrets, passwords or OTPs. A score never authorizes a transaction. Stop after two failed questions and seek manual review.",
        "studio/policy.py",
    ),
    "wer": (
        "WER & CER",
        "Word error rate counts substitutions, deletions and insertions divided by reference words. Levenshtein dynamic programming needs only the previous and current rows.",
        "backend/asr_review.py",
    ),
    "rollout": (
        "Deployment & rollback",
        "A candidate must beat rules on held-out examples without slice regressions. An operator must promote it. Roll back to rules or an eligible previous version.",
        "studio/vault.py",
    ),
    "stream": (
        "Streaming speech",
        "WebSocket frames carry signed 16-bit mono PCM at 16 kHz. Audio stays in memory unless retention is separately authorized.",
        "studio/api.py",
    ),
    "rag": (
        "Retrieval & generation",
        "TF-IDF vectors encode character fragments. SQLite ranks cards by cosine distance. An optional local language model can select a citation, then draft a teaching note for review.",
        "studio/coach.py",
    ),
}


@lru_cache(maxsize=1)
def index():
    encoder = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    mat = encoder.fit_transform([k + " " + v[0] + " " + v[1] for k, v in CARDS.items()])
    return encoder, [
        (key, vec.toarray().astype("float32").tobytes()) for key, vec in zip(CARDS, mat)
    ]


@tool
def retrieve(topic: str) -> list[str]:
    """Retrieve up to three relevant public BOLIFIX playbook card IDs."""
    encoder, rows = index()
    q = encoder.transform([topic])
    if not q.nnz:
        return []
    db = sqlite3.connect(":memory:")
    try:
        db.enable_load_extension(True)
        sqlite_vec.load(db)
        db.enable_load_extension(False)
        db.execute("create table cards(id text, embedding blob)")
        db.executemany("insert into cards values(?,?)", rows)
        return [
            k
            for k, d in db.execute(
                "select id,vec_distance_cosine(embedding,?) as d from cards order by d limit 3",
                (q.toarray().astype("float32").tobytes(),),
            )
            if d < 0.92
        ]
    finally:
        db.close()


class State(TypedDict, total=False):
    topic: str
    ids: list[str]
    choice: str
    mode: str
    cards: list[dict]
    explanation: str


def select(state):
    # Local model gets a controlled topic and static candidate cards only.
    ids = state["ids"]
    topic = state["topic"]
    model = os.getenv("BOLIFIX_OLLAMA_MODEL")
    if not model or not ids or topic not in CARDS:
        return {"mode": "retrieval"}
    try:
        response = requests.post(
            "http://127.0.0.1:11434/api/chat",
            json={
                "model": model,
                "stream": False,
                "options": {"temperature": 0},
                "messages": [
                    {
                        "role": "system",
                        "content": "Choose the most helpful supplied citation for the topic. Use cite exactly once.",
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {"topic": topic, "sources": {k: CARDS[k] for k in ids}}
                        ),
                    },
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "cite",
                            "description": "Select one relevant playbook card",
                            "parameters": {
                                "type": "object",
                                "properties": {"id": {"type": "string", "enum": ids}},
                                "required": ["id"],
                            },
                        },
                    }
                ],
            },
            timeout=8,
            allow_redirects=False,
        )
        response.raise_for_status()
        call = response.json()["message"]["tool_calls"][0]["function"]
        if call["name"] == "cite" and call["arguments"]["id"] in ids:
            return {
                "choice": call["arguments"]["id"],
                "mode": "local model + retrieval",
            }
    except (requests.RequestException, TypeError, ValueError, KeyError, IndexError):
        pass
    return {"mode": "retrieval fallback"}


def local_chat(model, system, data):
    # No user-controlled prompts, raw transcript interpolation or action tools.
    response = requests.post(
        "http://127.0.0.1:11434/api/chat",
        json={
            "model": model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0, "num_predict": 180},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(data)},
            ],
        },
        timeout=12,
        allow_redirects=False,
    )
    response.raise_for_status()
    return json.loads(response.json()["message"]["content"])


def explain(state):
    if not state.get("choice"):
        return {}
    key = state["choice"]
    try:
        answer = local_chat(
            os.environ["BOLIFIX_OLLAMA_MODEL"],
            'Teach the supplied concept to a beginner in one sentence. Use only the supplied source. No operational advice or links. Return JSON {"sentence":"...","citation":"source id"}.',
            {"topic": state["topic"], "source id": key, "source": CARDS[key][1]},
        )
        sentence = answer["sentence"]
        if (
            answer["citation"] == key
            and isinstance(sentence, str)
            and 5 < len(sentence) <= 350
            and not any(c in sentence for c in ("<", ">", "/", "\n", "@"))
        ):
            return {"explanation": sentence}
    except (requests.RequestException, TypeError, ValueError, KeyError, IndexError):
        pass
    return {}


def critique(state):
    # An independent review pass is advisory. The UI labels generated prose.
    if not state.get("explanation"):
        return {}
    try:
        verdict = local_chat(
            os.getenv("BOLIFIX_CRITIC_MODEL") or os.environ["BOLIFIX_OLLAMA_MODEL"],
            'Check that all claims in the sentence follow from the source. Reject advice to act, share data, or change permissions. Return JSON {"supported":true} only if fully supported.',
            {"sentence": state["explanation"], "source": CARDS[state["choice"]][1]},
        )
        if verdict["supported"] is True:
            return {"mode": "local RAG + review"}
    except (requests.RequestException, TypeError, ValueError, KeyError, IndexError):
        pass
    return {"explanation": ""}


def ground(state):
    ids = state["ids"]
    first = state.get("choice")
    if first in ids:
        ids = [first] + [k for k in ids if k != first]
    return {
        "cards": [
            {"id": k, "title": CARDS[k][0], "body": CARDS[k][1], "source": CARDS[k][2]}
            for k in ids
        ]
    }


graph = StateGraph(State)
graph.add_node("search", lambda s: {"ids": retrieve.invoke({"topic": s["topic"]})})
graph.add_node("select", select)
graph.add_node("teach", explain)
graph.add_node("check", critique)
graph.add_node("ground", ground)
graph.add_edge(START, "search")
graph.add_edge("search", "select")
graph.add_edge("select", "teach")
graph.add_edge("teach", "check")
graph.add_edge("check", "ground")
graph.add_edge("ground", END)
workflow = graph.compile()


def coach(topic):
    if topic not in CARDS:
        raise ValueError("Select a public topic")
    result = workflow.invoke({"topic": topic})
    return {
        "mode": result["mode"],
        "cards": result["cards"],
        "explanation": result.get("explanation", ""),
    }
