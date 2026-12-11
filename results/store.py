from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Callable, Iterable

from controller.contracts import RunResult, result_from_dict, result_to_dict

DEFAULT_HISTORY_PATH = Path("results") / "exports" / "history.jsonl"


class ResultsStore:
    def __init__(self, path: str | Path | None = None, autosave: bool = True,
                 max_records: int = 3000):
        self._results: list[RunResult] = []
        self._lock = threading.Lock()
        self._listeners: list[Callable[[RunResult], None]] = []
        self.path = Path(path) if path else None
        self.autosave = autosave and self.path is not None
        self.max_records = max_records
        if self.path is not None and self.path.exists():
            self._results.extend(self._read_jsonl(self.path))

    def add(self, result: RunResult) -> None:
        with self._lock:
            self._results.append(result)
        if self.autosave:
            try:
                self._append_jsonl(result, self.path)
            except OSError:
                pass
        for callback in list(self._listeners):
            try:
                callback(result)
            except Exception:
                pass

    def all(self) -> list[RunResult]:
        with self._lock:
            return list(self._results)

    def __len__(self) -> int:
        with self._lock:
            return len(self._results)

    def clear(self, delete_file: bool = False) -> None:
        with self._lock:
            self._results.clear()
        if delete_file and self.path is not None and self.path.exists():
            self.path.unlink()

    def filter(self, predicate: Callable[[RunResult], bool] | None = None, *,
               problem: str | None = None, mode: str | None = None,
               dataset_size: int | None = None, n_workers: int | None = None,
               exclude_failed: bool = False) -> list[RunResult]:
        out = []
        for r in self.all():
            c = r.config
            if problem is not None and c.problem != problem:
                continue
            if mode is not None and c.mode != mode:
                continue
            if dataset_size is not None and c.dataset_size != dataset_size:
                continue
            if n_workers is not None and c.n_workers != n_workers:
                continue
            if exclude_failed and has_error(r):
                continue
            if predicate is not None and not predicate(r):
                continue
            out.append(r)
        return out

    def on_add(self, callback: Callable[[RunResult], None]) -> None:
        self._listeners.append(callback)

    def save_json(self, path: str | Path) -> int:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = [result_to_dict(r, max_records=self.max_records) for r in self.all()]
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle)
        return len(data)

    def load_json(self, path: str | Path, replace: bool = False) -> int:
        path = Path(path)
        text = path.read_text(encoding="utf-8").strip()
        loaded: list[RunResult] = []
        if text.startswith("["):
            for item in json.loads(text):
                loaded.append(result_from_dict(item))
        else:
            loaded = self._read_jsonl(path)
        with self._lock:
            if replace:
                self._results.clear()
            self._results.extend(loaded)
        return len(loaded)

    def _append_jsonl(self, result: RunResult, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(result_to_dict(result, max_records=self.max_records)) + "\n")

    @staticmethod
    def _read_jsonl(path: Path) -> list[RunResult]:
        results = []
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    results.append(result_from_dict(json.loads(line)))
                except (ValueError, KeyError, TypeError):
                    continue
        return results


def has_error(result: RunResult) -> bool:
    return any(isinstance(e, dict) and e.get("kind") == "experiment_error"
               for e in (result.events or []))


def was_stopped(result: RunResult) -> bool:
    return any(isinstance(e, dict) and e.get("kind") == "experiment_stopped"
               for e in (result.events or []))


def status_of(result: RunResult) -> str:
    if has_error(result):
        return "error"
    if was_stopped(result):
        return "stopped"
    return "ok"
