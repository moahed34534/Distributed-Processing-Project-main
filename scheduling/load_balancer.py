import math
import random


def _by_range(tasks):
    for index, task in enumerate(tasks):
        try:
            valid = len(task) == 3
        except TypeError:
            valid = False
        if not valid:
            raise ValueError(
                f"task at index {index} must be (chunk_id, start, end), got {task!r}"
            )
    return sorted(tasks, key=lambda task: (task[1], task[2], task[0]))


def rebalance(tasks, n_workers):
    if n_workers < 1:
        raise ValueError("n_workers must be at least 1")
    ordered = _by_range(tasks)
    if not ordered:
        return []
    costs = sorted(end - start for _, start, end in ordered)
    positive = [cost for cost in costs if cost > 0]
    if not positive:
        return [(i, start, end) for i, (_, start, end) in enumerate(ordered)]
    median = positive[len(positive) // 2]
    target = max(1, min(median, math.ceil(sum(costs) / (n_workers * 4))))
    pieces = []
    for _, start, end in ordered:
        cost = end - start
        if cost <= target:
            pieces.append((start, end))
            continue
        parts = math.ceil(cost / target)
        base, extra = divmod(cost, parts)
        position = start
        for j in range(parts):
            size = base + (1 if j < extra else 0)
            pieces.append((position, position + size))
            position += size
    plan = [(i, start, end) for i, (start, end) in enumerate(pieces)]
    return sorted(plan, key=lambda task: (-(task[2] - task[1]), task[0]))


def make_uneven(tasks, seed):
    ordered = _by_range(tasks)
    n = len(ordered)
    rng = random.Random(seed)
    budget = min(max(n // 2, 5), n - 1)
    sizes = []
    for _ in range(max(1, n // 10)):
        factor = min(rng.randint(5, 10), budget)
        if factor < 5:
            break
        sizes.append(factor)
        budget -= factor
    if not sizes:
        return [(i, start, end) for i, (_, start, end) in enumerate(ordered)]
    sizes += [1] * (n - sum(sizes))
    rng.shuffle(sizes)
    merged = []
    index = 0
    for size in sizes:
        group = ordered[index:index + size]
        merged.append((len(merged), group[0][1], group[-1][2]))
        index += size
    return merged
