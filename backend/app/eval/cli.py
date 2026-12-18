"""Single-command CLI for running ScholarGPT reproducible Phase 3 evaluations."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from app.config import PROJECT_ROOT, Settings
from app.eval.runner import run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ScholarGPT 4-way RAG evaluation benchmark.")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "backend" / "eval_corpus" / "results",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        tmp = Path(tmp_dir)
        settings = Settings(
            app_env="eval",
            database_path=tmp / "eval.db",
            upload_dir=tmp / "uploads",
            index_dir=tmp / "indexes",
            model_cache_dir=PROJECT_ROOT / "backend" / "data" / "models",
            gemini_api_key=None,  # Reproducible offline deterministic run unless explicitly testing LLM
        )
        report = run_benchmark(
            settings=settings,
            dataset_path=PROJECT_ROOT / "backend" / "eval_corpus" / "eval_dataset.json",
            corpus_pdf_dir=PROJECT_ROOT / "backend" / "eval_corpus" / "pdfs",
            split=args.split,
            output_dir=args.output_dir,
        )

    summary = {
        "run_id": report["run_id"],
        "split": args.split,
        "dataset": report["dataset"],
        "performance_and_caching": report["performance_and_caching"],
        "ablation": {
            cfg: {
                "metrics": data["metrics"],
                "latency_ms": data["latency_ms"],
                "failure_count": data["failure_count"],
                "failure_breakdown": data["failure_breakdown"],
            }
            for cfg, data in report["ablation"].items()
        },
        "grounding_and_safety": {
            "deterministic_metrics": report["grounding_and_safety"]["deterministic_metrics"],
            "model_judged_metrics": report["grounding_and_safety"]["model_judged_metrics"],
        },
        "reranker_ranking_shifts_vs_rrf": report["reranker_ranking_shifts_vs_rrf"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
