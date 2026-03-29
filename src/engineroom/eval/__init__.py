"""Evaluation dataset and parity scoring modules."""

from engineroom.eval.dataset import ExtractionCase, generate_extraction_suite, load_extraction_cases
from engineroom.eval.scorer import (
    StrictExtractionOutput,
    evaluate_parity_pair,
    paired_bootstrap_ci,
    score_extraction_case,
)

__all__ = [
    "ExtractionCase",
    "StrictExtractionOutput",
    "evaluate_parity_pair",
    "generate_extraction_suite",
    "load_extraction_cases",
    "paired_bootstrap_ci",
    "score_extraction_case",
]
