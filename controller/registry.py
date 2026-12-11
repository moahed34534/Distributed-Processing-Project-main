"""Explicit registry for problem plugins and execution-mode factories."""
from __future__ import annotations

import importlib
from typing import Any, Callable

PROBLEMS: dict[str, Any] = {}
EXECUTORS: dict[str, Callable[..., Any]] = {}
PROBLEM_MODULES = {
    "kmeans": "algorithms.kmeans",
    "montecarlo": "algorithms.monte_carlo",
}
EXECUTOR_MODULES = {
    "sequential": ("processing.sequential", ("SequentialExecutor",)),
    "multicore": ("processing.multiprocessing_engine", ("MultiprocessingExecutor", "MultiProcessingExecutor")),
    "distributed": ("processing.distributed_engine", ("DaskExecutor", "DistributedExecutor")),
}


def register_problem(name: str, problem: Any) -> None:
    if name not in {"kmeans", "montecarlo"}:
        raise ValueError(f"Unsupported problem name: {name}")
    if name in PROBLEMS and PROBLEMS[name] is not problem:
        raise ValueError(f"Problem already registered: {name}")
    PROBLEMS[name] = problem


def register_executor(mode: str, factory: Callable[..., Any]) -> None:
    if mode not in {"sequential", "multicore", "distributed"}:
        raise ValueError(f"Unsupported executor mode: {mode}")
    if not callable(factory):
        raise TypeError("executor factory must be callable")
    EXECUTORS[mode] = factory


def _load_problem(name: str) -> Any:
    module_name = PROBLEM_MODULES.get(name)
    if module_name is None:
        raise ValueError(f"Unknown problem '{name}'.")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise RuntimeError(f"Cannot load {name} plugin ({module_name}): {exc}") from exc
    # Support either a module-level singleton or the conventional class name.
    for attr in ("PROBLEM", "problem"):
        if hasattr(module, attr):
            instance = getattr(module, attr)
            register_problem(name, instance)
            return instance
    class_names = ("KMeansProblem",) if name == "kmeans" else ("MonteCarloProblem",)
    for attr in class_names:
        if hasattr(module, attr):
            instance = getattr(module, attr)()
            register_problem(name, instance)
            return instance
    raise RuntimeError(f"{module_name} must expose PROBLEM/problem or {class_names[0]}.")


def _load_executor(mode: str) -> Callable[..., Any]:
    if mode not in EXECUTOR_MODULES:
        raise ValueError(f"Unknown execution mode '{mode}'.")
    module_name, candidates = EXECUTOR_MODULES[mode]
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise RuntimeError(f"Cannot load {mode} executor ({module_name}): {exc}") from exc
    for attr in candidates:
        if hasattr(module, attr):
            factory = getattr(module, attr)
            register_executor(mode, factory)
            return factory
    raise RuntimeError(f"{module_name} must expose one of: {', '.join(candidates)}")


def get_problem(name: str) -> Any:
    return PROBLEMS[name] if name in PROBLEMS else _load_problem(name)


def get_executor_factory(mode: str) -> Callable[..., Any]:
    return EXECUTORS[mode] if mode in EXECUTORS else _load_executor(mode)


def create_executor(mode: str, cfg: Any, monitor: Any = None, stop_event: Any = None) -> Any:
    factory = get_executor_factory(mode)
    # Team engine constructors may not yet accept stop_event; keep compatibility.
    try:
        return factory(cfg=cfg, monitor=monitor, stop_event=stop_event)
    except TypeError as exc:
        if "stop_event" not in str(exc):
            raise
        return factory(cfg=cfg, monitor=monitor)


def registered_problems() -> tuple[str, ...]:
    return tuple(sorted(PROBLEMS))


def registered_executors() -> tuple[str, ...]:
    return tuple(sorted(EXECUTORS))
