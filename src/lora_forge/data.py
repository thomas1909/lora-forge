"""Dataset curation: validation, aggressive cleaning, leakage-free splits.

Task: classification de clauses contractuelles françaises
(resiliation | confidentialite | responsabilite | paiement).
Each example carries a `source_id` (the contract it came from): the splits are
grouped by source so two clauses of the same contract never straddle
train/test — that is the data-leakage trap the build guide warns about.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

LABELS = ("resiliation", "confidentialite", "responsabilite", "paiement")


class Example(BaseModel):
    instruction: str
    input: str
    output: str
    source_id: str


class SplitDataset(BaseModel):
    train: list[Example]
    validation: list[Example]
    test: list[Example]

    def sizes(self) -> tuple[int, int, int]:
        return len(self.train), len(self.validation), len(self.test)


def load_examples(path: Path) -> list[Example]:
    examples = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            examples.append(Example.model_validate(json.loads(line)))
    return examples


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().strip())


def clean(examples: list[Example]) -> list[Example]:
    """Drop exact duplicates, malformed labels, and empty inputs."""
    seen: set[str] = set()
    kept: list[Example] = []
    for ex in examples:
        if ex.output not in LABELS:
            continue
        if not ex.input.strip():
            continue
        digest = hashlib.sha1(_norm(ex.input).encode()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        kept.append(ex)
    return kept


def near_duplicates(examples: list[Example], threshold: float = 0.85) -> list[tuple[int, int]]:
    """Token-jaccard near-dup pairs — review before training."""
    token_sets = [set(_norm(ex.input).split()) for ex in examples]
    pairs = []
    for i in range(len(examples)):
        for j in range(i + 1, len(examples)):
            a, b = token_sets[i], token_sets[j]
            if a and b and len(a & b) / len(a | b) >= threshold:
                pairs.append((i, j))
    return pairs


def split(examples: list[Example], ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
          seed: int = 42) -> SplitDataset:
    """Grouped split: all clauses of one contract land in the same split."""
    groups: dict[str, list[Example]] = {}
    for ex in examples:
        groups.setdefault(ex.source_id, []).append(ex)
    # Deterministic order: hash of source_id with the seed.
    ordered = sorted(groups.items(), key=lambda kv: hashlib.sha256(
        f"{seed}:{kv[0]}".encode()).hexdigest())
    total = len(examples)
    train: list[Example] = []
    val: list[Example] = []
    test: list[Example] = []
    for _, items in ordered:
        if len(train) < ratios[0] * total:
            train.extend(items)
        elif len(val) < ratios[1] * total:
            val.extend(items)
        else:
            test.extend(items)
    return SplitDataset(train=train, validation=val, test=test)


def assert_no_leakage(ds: SplitDataset) -> None:
    s_train = {ex.source_id for ex in ds.train}
    s_val = {ex.source_id for ex in ds.validation}
    s_test = {ex.source_id for ex in ds.test}
    overlap = (s_train & s_val) | (s_train & s_test) | (s_val & s_test)
    if overlap:
        raise AssertionError(f"fuite de données : sources partagées {overlap}")


class Benchmark(BaseModel):
    """Handcrafted eval set: edge cases + a general-capability subset used to
    detect catastrophic forgetting."""

    domain_cases: list[Example]
    general_cases: list[dict] = Field(default_factory=list)


def load_benchmark(path: Path) -> Benchmark:
    return Benchmark.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


def to_chat_format(ex: Example) -> dict:
    """Instruction-following format consumed by TRL's SFTTrainer."""
    return {
        "messages": [
            {"role": "system", "content": ex.instruction},
            {"role": "user", "content": ex.input},
            {"role": "assistant", "content": ex.output},
        ]
    }
