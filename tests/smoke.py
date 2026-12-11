"""Six-combination integration smoke test required by the team plan.

Run from the project root:
    python -m tests.smoke

This test intentionally uses the real registered problem plugins and real
Sequential/Multiprocessing/Dask executors. It fails with an actionable list
when a teammate's plugin has not yet been merged; it never labels FakeExecutor
as a real execution mode.
"""
from __future__ import annotations

import sys
import traceback

from controller.contracts import ExperimentConfig
from controller.experiment_controller import ExperimentController
from controller import registry

PROBLEMS = ("kmeans", "montecarlo")
MODES = ("sequential", "multicore", "distributed")


def _tiny_config(problem: str, mode: str) -> ExperimentConfig:
    params = {
        "K": 2, "k": 2, "max_iter": 5, "dimensions": 2,
        "n_simulations": 200, "n_paths": 200, "n_steps": 10,
        "dataset_size": 120,
    }
    return ExperimentConfig(
        problem=problem, mode=mode, n_workers=2 if mode != "sequential" else 1,
        chunk_size=25, scheduling="static", load_balancing=False,
        uneven_chunks=False, repetitions=1, seed=2026,
        dataset_size=120, params=params)


def main() -> int:
    failures = []
    passed = 0
    print("Distributed Processing: six-combination smoke test")
    print("Using real problem plugins and real execution engines.\n")
    for problem in PROBLEMS:
        for mode in MODES:
            label = f"{problem:10s} | {mode:11s}"
            try:
                cfg = _tiny_config(problem, mode)
                controller = ExperimentController()
                result = controller.run(cfg)
                errors = [event.get("error", "unknown error") for event in result.events
                          if event.get("kind") == "experiment_error"]
                if errors:
                    raise RuntimeError("; ".join(errors))
                if any(event.get("kind") == "experiment_stopped" for event in result.events):
                    raise RuntimeError("run unexpectedly stopped")
                if not result.answer.get("repetitions"):
                    raise RuntimeError("problem returned no answer")
                if not result.chunk_plan:
                    raise RuntimeError("no chunk plan was recorded")
                print(f"PASS  {label}  ({result.total_time:.3f}s)")
                passed += 1
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                failures.append((label, detail))
                print(f"FAIL  {label}  {detail}")

    print(f"\nResult: {passed}/6 combinations passed.")
    if failures:
        print("\nIntegration blockers:")
        for label, detail in failures:
            print(f"- {label}: {detail}")
        print("\nCheck that the problem plugins and engine classes are merged, "
              "registered, and follow controller/contracts.py.")
        return 1
    print("SMOKE OK: both problems completed in all three real execution modes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
