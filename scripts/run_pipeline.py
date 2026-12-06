"""CLI entry point to run the full Phase 1 VisuBench AI bar-chart pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from visubench.config import DATA_DIR
from visubench.evaluator.adapters import (
    DEFAULT_GEMINI_MODEL,
    ModelAPIError,
    test_gemini_connection,
)
from visubench.pipeline import (
    run_benchmark_evaluation,
    run_benchmark_generation,
    run_corrupt_task_verification_demo,
)
from visubench.storage.db import VisuBenchStore


def main() -> int:
    parser = argparse.ArgumentParser(description="Run VisuBench AI Bar-Chart Pipeline")
    parser.add_argument("--num-tasks", type=int, default=24, help="Number of counterfactual task pairs to generate (min 20 recommended)")
    parser.add_argument("--seed", type=int, default=42, help="Master random seed for reproducibility")
    parser.add_argument("--run-id", type=str, default=None, help="Reuse an existing run_id instead of generating a new suite")
    parser.add_argument("--max-pairs", type=int, default=None, help="Limit evaluation to first N verified pairs (e.g., 3 for smoke test)")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["mock-vlm-strong", "mock-vlm-prior-biased", "mock-vlm-fragile"],
        help="Model IDs to evaluate (e.g., gemini-2.5-flash or mock-vlm-strong)",
    )
    parser.add_argument("--test-gemini", action="store_true", help="Run Gemini API connection test before exiting or evaluating")
    parser.add_argument("--gemini-model", type=str, default=DEFAULT_GEMINI_MODEL, help="Gemini model ID for --test-gemini")
    parser.add_argument("--name", type=str, default=None, help="Optional run name")
    args = parser.parse_args()

    if args.test_gemini:
        res = test_gemini_connection(model_id=args.gemini_model)
        print(f"[Gemini Connection Test] model={res.model_id} | ok={res.ok} | latency={res.latency_ms:.0f}ms | {res.message}")
        if not res.ok:
            return 1
        if args.run_id is None and args.models == ["mock-vlm-strong", "mock-vlm-prior-biased", "mock-vlm-fragile"]:
            return 0

    store = VisuBenchStore()
    if args.run_id:
        summary = store.get_run(args.run_id)
        if summary is None:
            print(f"ERROR: Run '{args.run_id}' not found in SQLite.", file=sys.stderr)
            return 1
        print(f"=== Reusing existing verified run: {summary.run_id} ({summary.verified_tasks} verified pairs) ===")
    else:
        print(f"=== VisuBench AI — Bar-Chart Pipeline (tasks={args.num_tasks}, seed={args.seed}) ===")
        summary, _pairs = run_benchmark_generation(
            num_tasks=args.num_tasks,
            seed=args.seed,
            name=args.name,
            store=store,
        )
        print(
            f"[Factory & OpenCV Verifier] run_id={summary.run_id} | "
            f"verified={summary.verified_tasks}/{summary.requested_tasks} | "
            f"rejected={summary.rejected_tasks} | pass_rate={summary.verification_pass_rate:.1%}"
        )

        export_path = DATA_DIR / "exports" / f"{summary.run_id}_verified.jsonl"
        store.export_verified_jsonl(summary.run_id, export_path)
        print(f"[Dataset Export] Saved verified JSONL to: {export_path}")

    try:
        summary, _outcomes = run_benchmark_evaluation(
            run_id=summary.run_id,
            model_ids=args.models,
            store=store,
            max_pairs=args.max_pairs,
        )
    except ModelAPIError as exc:
        print(f"API ERROR [{exc.error_type}]: {exc}", file=sys.stderr)
        return 1

    print("\n=== Counterfactual Model Evaluation Summary ===")
    header = (
        f"{'Model':<24} {'Mode':<6} {'Pairs':>5} {'BaseAcc':>8} {'CFAcc':>8} {'Consist':>8} "
        f"{'Drop':>7} {'Blind':>8} {'Cache':>5}"
    )
    print(header)
    print("-" * len(header))
    for m in summary.metrics:
        mode_tag = "REAL" if m.evaluation_mode.value == "real" else "MOCK"
        print(
            f"{m.model_id:<24} "
            f"{mode_tag:<6} "
            f"{m.total_pairs:>5d} "
            f"{m.base_accuracy:>7.1%} "
            f"{m.cf_accuracy:>7.1%} "
            f"{m.pairwise_consistency:>7.1%} "
            f"{m.accuracy_drop:>6.1%} "
            f"{m.visual_blindness_rate:>7.1%} "
            f"{m.cache_hits:>5d}"
        )

    print("\n=== Automated Weakness Findings ===")
    for m in summary.metrics:
        print(f"\n[{m.model_id}] ({m.provider})")
        for f in m.weakness_findings:
            print(f"  - {f}")

    # Verify the independent verifier rejects deliberately corrupted tasks
    print("\n=== Independent Verifier Negative Sanity Checks ===")
    for mode in ("wrong_label", "two_bars_mutated", "visual_occlusion"):
        res = run_corrupt_task_verification_demo(seed=args.seed + 500, corruption_mode=mode)
        status = res["report"]["status"]
        reasons = "; ".join(res["report"]["rejection_reasons"])
        print(f"  - corruption='{mode}' -> status={status.upper()} | {reasons}")
        if res["report"]["passed"]:
            print(f"ERROR: Verifier failed to catch corruption '{mode}'!", file=sys.stderr)
            return 1

    print("\nPipeline completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

