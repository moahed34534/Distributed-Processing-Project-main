"""
Shared contracts for the Distributed Processing project.

Contract A: Shared data classes
Contract B: Problem interface
Contract C: Executor interface
Contract D: Scheduler interface

All team members must follow these contracts.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict, fields
from typing import Any, Callable, Protocol, Sequence, TypeAlias
import time


# ============================================================
# Exceptions
# ============================================================

class StopRequested(Exception):
    """Raised when the user requests an experiment to stop."""


# ============================================================
# Contract A: Shared Data Classes
# ============================================================

@dataclass
class ExperimentConfig:
    problem: str = "kmeans"
    # "kmeans" | "montecarlo"

    mode: str = "sequential"
    # "sequential" | "multicore" | "distributed"

    n_workers: int = 2
    chunk_size: int = 10_000

    scheduling: str = "dynamic"
    # "static" | "dynamic"

    load_balancing: bool = False

    uneven_chunks: bool = False
    # A few chunks become 5-10x larger using make_uneven.

    repetitions: int = 1
    seed: int = 42
    dataset_size: int = 100_000

    params: dict[str, Any] = field(default_factory=dict)
    # K, max_iter, tol, n_assets, var_level, etc.
    #
    # params["dataset_path"] = None -> Generate data.
    # params["dataset_path"] = "path/to/file" -> Load data.
    # params["task_delay"] = seconds -> Optional demo delay.

    def __post_init__(self):
        if self.problem not in {"kmeans", "montecarlo"}:
            raise ValueError(
                f"Unsupported problem: {self.problem}"
            )

        if self.mode not in {
            "sequential",
            "multicore",
            "distributed"
        }:
            raise ValueError(
                f"Unsupported execution mode: {self.mode}"
            )

        if self.scheduling not in {"static", "dynamic"}:
            raise ValueError(
                f"Unsupported scheduling strategy: {self.scheduling}"
            )

        if self.n_workers < 1:
            raise ValueError("n_workers must be at least 1.")

        if self.chunk_size < 1:
            raise ValueError("chunk_size must be at least 1.")

        if self.repetitions < 1:
            raise ValueError("repetitions must be at least 1.")

        if self.dataset_size < 1:
            raise ValueError("dataset_size must be at least 1.")

        if not isinstance(self.params, dict):
            raise TypeError("params must be a dictionary.")


@dataclass
class TaskRecord:
    """
    Records the execution timeline of one task.

    Used by the monitoring system and worker timeline chart.
    """

    task_id: int = 0
    chunk_id: int = 0
    iteration: int = 0

    worker_id: str = ""

    submitted: float = 0.0
    start: float = 0.0
    end: float = 0.0
    received: float = 0.0

    status: str = "ok"
    # "ok" | "failed" | "retried"

    def __post_init__(self):
        if self.status not in {"ok", "failed", "retried"}:
            raise ValueError(
                f"Invalid task status: {self.status}"
            )


@dataclass
class RunResult:
    """
    Stores the complete result of one experiment repetition.
    """

    config: ExperimentConfig = field(
        default_factory=ExperimentConfig
    )

    total_time: float = 0.0

    task_records: list[TaskRecord] = field(
        default_factory=list
    )

    answer: dict[str, Any] = field(
        default_factory=dict
    )

    quality: dict[str, Any] = field(
        default_factory=dict
    )

    peak_ram_mb: float = 0.0
    cpu_avg: float = 0.0

    events: list[dict[str, Any]] = field(
        default_factory=list
    )

    # (chunk_id, start, end) tuples actually used.
    # Includes changes caused by uneven chunks and rebalancing.
    chunk_plan: list[tuple[int, int, int]] = field(
        default_factory=list
    )

    repetition: int = 0
    startup_time: float = 0.0

    timestamp: float = field(
        default_factory=time.time
    )


# ============================================================
# Contract B: Problem Interface
# ============================================================

class Problem(Protocol):
    """
    Interface implemented by K-Means and Monte Carlo.
    """

    name: str

    param_spec: dict[str, Any]

    def generate_data(
        self,
        cfg: ExperimentConfig
    ) -> Any:
        """
        Generate or load the dataset using the experiment config.
        """
        ...

    def make_chunks(
        self,
        data: Any,
        cfg: ExperimentConfig
    ) -> Sequence[Any]:
        """
        Divide the dataset into chunks.
        """
        ...

    def run(
        self,
        executor: Executor,
        data: Any,
        cfg: ExperimentConfig,
        monitor: Any
    ) -> Any:
        """
        Execute the complete algorithm using the selected executor.
        """
        ...


# ============================================================
# Contract C: Executor Interface
# ============================================================

ChunkFunction: TypeAlias = Callable[[Any, Any], Any]


class Executor(Protocol):
    """
    Interface implemented by SequentialExecutor,
    MultiprocessingExecutor, and DaskExecutor.
    """

    def map(
        self,
        func: ChunkFunction,
        chunks: Sequence[Any],
        shared: Any = None
    ) -> list[Any]:
        """
        Run func(chunk, shared) on every chunk.

        Requirements:
        - Return partial results in chunk order.
        - Report every task to the monitor.
        - Respect the selected scheduling strategy.
        - Support load balancing when enabled.
        - Preserve chunk IDs when tasks are rescheduled.
        """
        ...


# ============================================================
# Contract D: Scheduler Interface
# ============================================================

# A task is represented by:
# (chunk_id, start, end)
#
# Its estimated cost is:
# end - start

Task: TypeAlias = tuple[int, int, int]


# One list of chunk IDs per worker.
StaticAssign: TypeAlias = Callable[
    [Sequence[Task], int],
    list[list[int]]
]

# Returns the order in which chunk IDs enter the shared queue.
DynamicOrder: TypeAlias = Callable[
    [Sequence[Task]],
    list[int]
]

# Returns new tasks after splitting large chunks.
Rebalance: TypeAlias = Callable[
    [Sequence[Task], int],
    list[Task]
]

# Creates uneven chunks deterministically using the given seed.
MakeUneven: TypeAlias = Callable[
    [Sequence[Task], int],
    list[Task]
]


class Scheduler(Protocol):
    """
    Contract D: Implemented by Member 6.

    Actual implementations belong in scheduling/ modules.
    These functions must be pure:
    - No imports from processing/.
    - No printing.
    - No uncontrolled randomness.
    """

    def static_assign(
        self,
        tasks: Sequence[Task],
        n_workers: int
    ) -> list[list[int]]:
        """
        Assign chunk IDs to workers before execution starts.
        """
        ...

    def dynamic_order(
        self,
        tasks: Sequence[Task]
    ) -> list[int]:
        """
        Return the order in which chunk IDs enter the shared queue.
        """
        ...

    def rebalance(
        self,
        tasks: Sequence[Task],
        n_workers: int
    ) -> list[Task]:
        """
        Split large chunks into smaller chunks.
        """
        ...

    def make_uneven(
        self,
        tasks: Sequence[Task],
        seed: int
    ) -> list[Task]:
        """
        Create uneven chunks deterministically.

        The same input and seed must produce the same output.
        """
        ...


# ============================================================
# JSON Serialization Helpers
# ============================================================

def to_jsonable(obj: Any) -> Any:
    """
    Convert supported Python and NumPy objects
    into JSON-compatible structures.
    """

    try:
        import numpy as np

        if isinstance(obj, np.ndarray):
            return obj.tolist()

        if isinstance(obj, np.generic):
            return obj.item()

    except ImportError:
        pass

    if isinstance(obj, dict):
        return {
            str(key): to_jsonable(value)
            for key, value in obj.items()
        }

    if isinstance(obj, (list, tuple)):
        return [
            to_jsonable(value)
            for value in obj
        ]

    if hasattr(obj, "__dataclass_fields__"):
        return to_jsonable(asdict(obj))

    return obj


def _pick(cls: type, data: dict) -> Any:
    """
    Create a dataclass instance using only recognized fields.

    This allows older saved results to be loaded even if
    newer versions contain additional fields.
    """

    valid_names = {
        item.name for item in fields(cls)
    }

    return cls(
        **{
            key: value
            for key, value in data.items()
            if key in valid_names
        }
    )


def result_to_dict(
    result: RunResult,
    max_records: int = 3000
) -> dict[str, Any]:
    """
    Convert a RunResult into a JSON-compatible dictionary.

    If there are too many task records, reduce the number
    of successful records while preserving failed and
    retried records.
    """

    if max_records < 1:
        raise ValueError("max_records must be at least 1.")

    data = to_jsonable(result)

    records = data["task_records"]

    if len(records) > max_records:

        important_records = [
            record
            for record in records
            if record["status"] in {"failed", "retried"}
        ]

        normal_records = [
            record
            for record in records
            if record["status"] == "ok"
        ]

        remaining_slots = max(
            0,
            max_records - len(important_records)
        )

        if remaining_slots == 0:
            selected_records = important_records

        else:
            step = max(
                1,
                len(normal_records) / remaining_slots
            )

            sampled_records = [
                normal_records[int(i * step)]
                for i in range(remaining_slots)
                if int(i * step) < len(normal_records)
            ]

            selected_records = (
                sampled_records + important_records
            )

        selected_records.sort(
            key=lambda record: (
                record["submitted"],
                record["task_id"]
            )
        )

        data["task_records"] = selected_records

    return data


def result_from_dict(data: dict) -> RunResult:
    """
    Reconstruct a RunResult from a saved dictionary.
    """

    config = _pick(
        ExperimentConfig,
        data["config"]
    )

    records = [
        _pick(TaskRecord, record)
        for record in data.get("task_records", [])
    ]

    remaining_data = {
        key: value
        for key, value in data.items()
        if key not in {"config", "task_records"}
    }

    result = _pick(
        RunResult,
        remaining_data
    )

    result.config = config
    result.task_records = records

    result.chunk_plan = [
        tuple(chunk)
        for chunk in result.chunk_plan
    ]

    return result
