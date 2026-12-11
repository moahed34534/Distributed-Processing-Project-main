"""chunking.py - split a dataset into (start, end)  """
from numbers import Real


def make_ranges(total, chunk_size):
    """Return [(start, end), ...] covering 0..total exactly. The last chunk may be smaller."""
    if total < 0:
        raise ValueError("total must be >= 0")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    ranges = [(s, min(s + chunk_size, total)) for s in range(0, total, chunk_size)]
    check_ranges(ranges, total)
    return ranges


def check_ranges(ranges, total):
    """Self-check: no gaps, no overlaps, covers 0..total exactly. Raises ValueError if broken."""
    pos = 0
    for s, e in ranges:
        if s != pos:
            raise ValueError(f"gap or overlap at {s} (expected {pos})")
        if e <= s:
            raise ValueError(f"empty or reversed range ({s}, {e})")
        pos = e
    if pos != total:
        raise ValueError(f"ranges end at {pos}, expected {total}")
    return True


def chunk_to_task(index, chunk):
    """Turn one chunk into a scheduler task (chunk_id, start, end).

    chunk = (start, end)            -> chunk_id = its position in the list
    chunk = (chunk_id, start, end)  -> used as is
    anything else                   -> cost 1 (the scheduler still works)
    """
    if isinstance(chunk, (tuple, list)):
        if len(chunk) == 3 and all(isinstance(x, Real) for x in chunk):
            return (int(chunk[0]), chunk[1], chunk[2])
        if len(chunk) == 2 and all(isinstance(x, Real) for x in chunk):
            return (index, chunk[0], chunk[1])
    return (index, 0, 1)

