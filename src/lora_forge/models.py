"""Model clients behind one protocol.

The two stubs make the eval harness honest and demo-able offline:
- BaseModelStub: decent general knowledge, weak on the legal-clause domain;
- FineTunedStub: strong on the domain, slightly degraded general answers
  (so the catastrophic-forgetting check has something to catch).
A vLLM/Ollama client implements the same protocol for real evaluation.
"""

from __future__ import annotations

import re
from typing import Protocol

from .data import LABELS


class ModelClient(Protocol):
    name: str

    def generate(self, instruction: str, user_input: str) -> str: ...


_DOMAIN_KEYWORDS = {
    "resiliation": ["résili", "préavis", "rupture", "mettre fin"],
    "confidentialite": ["confidentiel", "divulg", "secret", "non-divulgation"],
    "responsabilite": ["responsab", "dommage", "préjudice", "indemnis"],
    "paiement": ["paiement", "facture", "règlement", "échéance", "pénalités de retard"],
}

_GENERAL_QA = {
    "capitale de la france": "Paris",
    "7 fois 8": "56",
    "auteur des misérables": "Victor Hugo",
    "plus grand océan": "l'océan Pacifique",
}


class BaseModelStub:
    name = "base-llama3-8b"

    def generate(self, instruction: str, user_input: str) -> str:
        text = user_input.lower()
        if "classe" in instruction.lower() or "clause" in instruction.lower():
            # Weak domain behavior: only the most obvious keyword works.
            if "résili" in text:
                return "resiliation"
            return "responsabilite"  # over-predicts the majority-looking class
        for q, a in _GENERAL_QA.items():
            if q in text:
                return a
        return "Je ne sais pas."


class FineTunedStub:
    name = "llama3-8b-lora-legal"

    def generate(self, instruction: str, user_input: str) -> str:
        text = user_input.lower()
        if "classe" in instruction.lower() or "clause" in instruction.lower():
            scores = {label: sum(1 for kw in kws if kw in text)
                      for label, kws in _DOMAIN_KEYWORDS.items()}
            best = max(scores, key=lambda label: scores[label])
            return best if scores[best] > 0 else "responsabilite"
        # Mild catastrophic forgetting: arithmetic drifts.
        for q, a in _GENERAL_QA.items():
            if q in text:
                return a if "fois" not in q else "54"
        return "Je ne sais pas."


def parse_label(output: str) -> str:
    out = output.strip().lower()
    for label in LABELS:
        if re.search(rf"\b{label}\b", out):
            return label
    return out.split()[0] if out else ""
