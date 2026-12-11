def _require_triples(tasks):
    for index, task in enumerate(tasks):
        try:
            valid = len(task) == 3
        except TypeError:
            valid = False
        if not valid:
            raise ValueError(
                f"task at index {index} must be (chunk_id, start, end), got {task!r}"
            )


def static_assign(tasks, n_workers):
    if n_workers < 1:
        raise ValueError("n_workers must be at least 1")
    _require_triples(tasks)
    chunk_ids = [task[0] for task in tasks]
    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("chunk_id values must be unique")
    return [chunk_ids[i::n_workers] for i in range(n_workers)]
