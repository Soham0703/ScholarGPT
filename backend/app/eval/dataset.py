"""Dataset loader and validator for ScholarGPT reproducible RAG benchmarks."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class EvalQuestion:
    """Single benchmark question with ground-truth evidence expectations."""

    id: str
    split: str
    category: str
    query: str
    expected_evidence: list[dict] = field(default_factory=list)


@dataclass(slots=True)
class EvalDataset:
    """Loaded evaluation dataset with metadata and filtered questions."""

    dataset_name: str
    version: str
    license: str
    corpus_files: list[str]
    questions: list[EvalQuestion]


def load_eval_dataset(dataset_path: Path, *, split: str = "all") -> EvalDataset:
    """Load and validate eval_dataset.json, optionally filtering by split ('dev'|'test'|'all')."""
    if split not in {"dev", "test", "all"}:
        raise ValueError("split must be one of: 'dev', 'test', 'all'")

    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    questions: list[EvalQuestion] = []
    for item in raw["questions"]:
        q = EvalQuestion(
            id=item["id"],
            split=item["split"],
            category=item["category"],
            query=item["query"],
            expected_evidence=item.get("expected_evidence", []),
        )
        if split == "all" or q.split == split:
            questions.append(q)

    return EvalDataset(
        dataset_name=raw["dataset_name"],
        version=raw["version"],
        license=raw.get("license", ""),
        corpus_files=raw.get("corpus_files", []),
        questions=questions,
    )
