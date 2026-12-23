"""Answer grading: exact numeric check first, LLM-as-judge otherwise."""
from __future__ import annotations

import json
import re

from eval.metrics import numeric_match

JUDGE_SYSTEM = """You grade answers from a document/lecture assistant against a reference.
Mark CORRECT if the answer states the same facts as the reference (wording may differ,
extra correct detail is fine). Mark INCORRECT if it contradicts, omits the key fact,
or refuses when the reference has an answer. Reply as JSON: {"correct": true|false, "reason": "..."}"""


def grade(question: str, reference: str, answer: str, llm=None) -> dict:
    num = numeric_match(reference, answer)
    if num is not None:
        return {"correct": num, "method": "numeric"}
    if llm is None:
        from app.llm.providers import get_answer_llm
        llm = get_answer_llm()
    from app.llm.base import TextPart
    raw = llm.complete(JUDGE_SYSTEM, [TextPart(
        f"QUESTION: {question}\nREFERENCE: {reference}\nANSWER: {answer}")], max_tokens=200, temperature=0)
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        verdict = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        verdict = {}
    return {"correct": bool(verdict.get("correct", False)), "reason": verdict.get("reason", raw[:200]),
            "method": "llm_judge"}
