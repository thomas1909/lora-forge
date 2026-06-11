"""Evaluation harness: benchmark any ModelClient, compare base vs fine-tuned
head-to-head, and check for catastrophic forgetting."""

from __future__ import annotations

from pydantic import BaseModel, Field

from .data import Benchmark, Example
from .models import ModelClient, parse_label


class CaseOutcome(BaseModel):
    input_excerpt: str
    expected: str
    predicted: str
    correct: bool


class ModelReport(BaseModel):
    model: str
    accuracy: float
    per_label: dict[str, float]
    outcomes: list[CaseOutcome]


class Comparison(BaseModel):
    base: ModelReport
    tuned: ModelReport
    improvement_pct_points: float
    helped: list[str] = Field(default_factory=list)    # cases fixed by tuning
    hurt: list[str] = Field(default_factory=list)      # regressions
    general_base_accuracy: float = 1.0
    general_tuned_accuracy: float = 1.0
    catastrophic_forgetting: bool = False


def evaluate_domain(model: ModelClient, cases: list[Example]) -> ModelReport:
    outcomes: list[CaseOutcome] = []
    per_label_hits: dict[str, list[bool]] = {}
    for case in cases:
        raw = model.generate(case.instruction, case.input)
        predicted = parse_label(raw)
        correct = predicted == case.output
        outcomes.append(CaseOutcome(
            input_excerpt=case.input[:60], expected=case.output,
            predicted=predicted, correct=correct))
        per_label_hits.setdefault(case.output, []).append(correct)
    accuracy = sum(o.correct for o in outcomes) / len(outcomes) if outcomes else 0.0
    return ModelReport(
        model=model.name, accuracy=round(accuracy, 4),
        per_label={k: round(sum(v) / len(v), 4) for k, v in per_label_hits.items()},
        outcomes=outcomes)


def evaluate_general(model: ModelClient, cases: list[dict]) -> float:
    if not cases:
        return 1.0
    hits = 0
    for case in cases:
        answer = model.generate("Réponds brièvement.", case["question"])
        hits += case["expected"].lower() in answer.lower()
    return round(hits / len(cases), 4)


def compare(base: ModelClient, tuned: ModelClient,
            benchmark: Benchmark,
            forgetting_tolerance: float = 0.10) -> Comparison:
    base_report = evaluate_domain(base, benchmark.domain_cases)
    tuned_report = evaluate_domain(tuned, benchmark.domain_cases)

    helped, hurt = [], []
    for b, t in zip(base_report.outcomes, tuned_report.outcomes):
        if not b.correct and t.correct:
            helped.append(b.input_excerpt)
        elif b.correct and not t.correct:
            hurt.append(b.input_excerpt)

    general_base = evaluate_general(base, benchmark.general_cases)
    general_tuned = evaluate_general(tuned, benchmark.general_cases)

    return Comparison(
        base=base_report,
        tuned=tuned_report,
        improvement_pct_points=round(
            (tuned_report.accuracy - base_report.accuracy) * 100, 2),
        helped=helped,
        hurt=hurt,
        general_base_accuracy=general_base,
        general_tuned_accuracy=general_tuned,
        catastrophic_forgetting=(general_base - general_tuned) > forgetting_tolerance,
    )


def headline(comparison: Comparison) -> str:
    return (
        f"Fine-tuning LoRA : précision domaine {comparison.base.accuracy:.0%} -> "
        f"{comparison.tuned.accuracy:.0%} "
        f"({comparison.improvement_pct_points:+.1f} pts) ; capacités générales "
        f"{comparison.general_tuned_accuracy:.0%} vs {comparison.general_base_accuracy:.0%}"
        + (" — ATTENTION oubli catastrophique détecté"
           if comparison.catastrophic_forgetting else "")
    )
