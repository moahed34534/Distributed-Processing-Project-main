"""Tests for benchmark/studies.py (the studies of section 6). No real engines needed:
every run uses FakeExecutor, so the whole file takes a few seconds.

    python -m pytest -q tests/test_studies.py

The times of fake runs mean nothing; these tests check the plumbing: the right configs are
built, the tables and files come out, --resume skips finished runs, bad options are refused.
FakeExecutor still runs the real chunk functions, so the answers are real: the last section
checks that no data is lost and that the studies do not change the results (section 8).
"""
import math

import pytest

from benchmark import studies
from processing.chunking import check_ranges
from benchmark.studies import (CHUNK_SIZES, PARALLEL_MODES, STUDIES, TABLE_COLUMNS,
                               default_params, default_workers, run_study, study_chunk_size,
                               study_load_balancing, study_scheduling, timeline_rows,
                               timeline_table, variant_label, variant_name, worker_table)

SMALL = 2_000          # points / simulations: small, so the fake runs are instant


# ---------------------------------------------------------------- configs
@pytest.mark.parametrize("problem", ["kmeans", "montecarlo"])
def test_6_1_builds_static_and_dynamic_with_equal_and_uneven_chunks(problem):
    configs = study_scheduling(problem, size=SMALL, workers=2)
    assert len(configs) == 2 * 2 * 2                       # 2 modes x (equal/uneven) x (static/dynamic)
    combos = {(c.mode, c.uneven_chunks, c.scheduling) for c in configs}
    assert len(combos) == 8
    assert all(not c.load_balancing for c in configs)
    assert {c.mode for c in configs} == set(PARALLEL_MODES)


@pytest.mark.parametrize("problem", ["kmeans", "montecarlo"])
def test_6_2_builds_the_three_variants_with_static_scheduling(problem):
    configs = study_load_balancing(problem, size=SMALL, workers=2)
    assert len(configs) == 2 * 3
    assert {c.scheduling for c in configs} == {"static"}
    assert {(c.uneven_chunks, c.load_balancing) for c in configs} == \
        {(False, False), (True, False), (True, True)}


def test_6_2_scheduling_can_be_changed():
    configs = study_load_balancing("kmeans", size=SMALL, workers=2, scheduling="dynamic")
    assert {c.scheduling for c in configs} == {"dynamic"}


def test_6_3_uses_the_four_project_chunk_sizes_when_the_dataset_is_big_enough():
    configs = study_chunk_size("kmeans", size=100_000, workers=2)
    assert sorted({c.chunk_size for c in configs}) == sorted(CHUNK_SIZES)
    assert len(configs) == 2 * len(CHUNK_SIZES)
    assert {c.scheduling for c in configs} == {"dynamic"}
    assert all(not c.uneven_chunks and not c.load_balancing for c in configs)


def test_6_3_skips_chunk_sizes_that_are_not_smaller_than_the_dataset():
    configs = study_chunk_size("kmeans", size=SMALL, workers=2)
    assert sorted({c.chunk_size for c in configs}) == [100, 1_000]


def test_6_3_skips_a_chunk_size_equal_to_the_dataset():
    configs = study_chunk_size("kmeans", size=1_000, workers=2, chunk_sizes=(100, 1_000))
    assert sorted({c.chunk_size for c in configs}) == [100]           # 1000 would be one single chunk


def test_6_3_never_returns_an_empty_study():
    configs = study_chunk_size("kmeans", size=50, workers=2)          # every size is too big
    assert configs and all(c.chunk_size < 50 for c in configs)


def test_all_configs_of_a_study_share_size_workers_and_seed():
    for build in (study_scheduling, study_load_balancing):
        configs = build("kmeans", size=SMALL, workers=3, seed=7)
        assert {(c.dataset_size, c.n_workers, c.seed) for c in configs} == {(SMALL, 3, 7)}
        assert len({c.chunk_size for c in configs}) == 1               # same chunking everywhere


def test_modes_can_be_limited():
    configs = study_scheduling("kmeans", size=SMALL, workers=2, modes=("multicore",))
    assert {c.mode for c in configs} == {"multicore"}
    assert len(configs) == 4


def test_default_sizes_and_workers():
    assert study_scheduling("kmeans")[0].dataset_size == 100_000
    assert study_scheduling("montecarlo")[0].dataset_size == 1_000_000
    assert 2 <= default_workers() <= 4
    assert study_scheduling("kmeans")[0].n_workers == default_workers()


def test_problem_params_are_copied_not_shared():
    configs = study_scheduling("kmeans", size=SMALL, workers=2)
    configs[0].params["k"] = 99
    assert configs[1].params["k"] == default_params("kmeans")["k"]


def test_unknown_problem_is_refused():
    with pytest.raises(ValueError):
        study_scheduling("sorting")
    with pytest.raises(ValueError):
        default_params("sorting")


def test_old_builder_names_still_work():
    assert studies.study_6_1_configs is study_scheduling
    assert studies.study_6_2_configs is study_load_balancing
    assert studies.study_6_3_configs is study_chunk_size


# ---------------------------------------------------------------- labels
def test_variant_names():
    assert variant_name(False, False) == "even chunks"
    assert variant_name(True, False) == "uneven chunks"
    assert variant_name(True, True) == "uneven + load balancing"
    cfg = study_load_balancing("kmeans", size=SMALL, workers=2)[2]
    assert variant_label(cfg) == "uneven + load balancing"


# ---------------------------------------------------------------- running (fake)
@pytest.mark.parametrize("study", ["6.1", "6.2", "6.3"])
@pytest.mark.parametrize("problem", ["kmeans", "montecarlo"])
def test_fake_run_gives_a_table_without_errors(study, problem):
    results, rows = run_study(study, problem, repeats=1, fake=True, verbose=False,
                              size=SMALL, workers=2)
    assert len(rows) == len(STUDIES[study](problem, size=SMALL, workers=2))
    assert all(row["errors"] == 0 for row in rows)
    for column in TABLE_COLUMNS[study]:
        if column in ("sse", "var"):                  # only one of them exists per problem
            continue
        assert column in rows[0], column


def test_unknown_study_is_refused():
    with pytest.raises(ValueError):
        run_study("6.9", fake=True)


def test_repeats_are_averaged_into_one_row_per_config():
    results, rows = run_study("6.2", "kmeans", repeats=2, fake=True, verbose=False,
                              size=SMALL, workers=2, modes=("multicore",))
    assert len(results) == 3 * 2
    assert len(rows) == 3
    assert all(row["runs"] == 2 for row in rows)


def test_uneven_chunks_make_fewer_chunks_and_load_balancing_restores_them():
    # Count the chunks of the plan, not n_tasks: n_tasks = chunks x K-Means iterations, and the
    # number of iterations could differ by one between chunkings (floating-point sums).
    results, _ = run_study("6.2", "kmeans", repeats=1, fake=True, verbose=False,
                           size=20_000, workers=2, modes=("multicore",))
    chunks = {variant_label(r.config): len(r.chunk_plan) for r in results}
    assert chunks["uneven chunks"] < chunks["even chunks"]
    assert chunks["uneven + load balancing"] == chunks["even chunks"]


def test_6_3_tasks_shrink_as_chunks_grow():
    results, rows = run_study("6.3", "kmeans", repeats=1, fake=True, verbose=False,
                              size=SMALL, workers=2, modes=("multicore",))
    chunks = {r.config.chunk_size: len(r.chunk_plan) for r in results}
    assert chunks == {100: 20, 1_000: 2}
    assert all(row["overhead_per_task"] is not None for row in rows)


def test_rows_are_sorted_in_a_stable_order():
    _, rows = run_study("6.3", "kmeans", repeats=1, fake=True, verbose=False,
                        size=SMALL, workers=2)
    keys = [(r["problem"], r["mode"], r["chunk_size"]) for r in rows]
    assert keys == sorted(keys)


def test_worker_table_and_timeline_cover_every_config():
    results, _ = run_study("6.2", "kmeans", repeats=2, fake=True, verbose=False,
                           size=SMALL, workers=2, modes=("multicore",))
    workers = worker_table(results)
    assert {w["variant"] for w in workers} == {"even chunks", "uneven chunks",
                                                "uneven + load balancing"}
    assert all(w["busy_time"] >= 0 for w in workers)

    timeline = timeline_table(results)
    assert {t["variant"] for t in timeline} == {w["variant"] for w in workers}
    assert all(t["end"] >= t["start"] >= 0 for t in timeline)
    assert timeline_rows(results[0])                      # one run on its own


def test_timeline_of_a_run_without_task_records_is_empty():
    results, _ = run_study("6.1", "kmeans", repeats=1, fake=True, verbose=False,
                           size=SMALL, workers=2, modes=("multicore",))
    results[0].task_records = []
    assert timeline_rows(results[0]) == []


# ---------------------------------------------------------------- command line
def test_main_dry_run_lists_experiments_and_runs_nothing(tmp_path, capsys):
    code = studies.main(["--dry-run", "--study", "6.3", "--problem", "kmeans",
                         "--size", "100000", "--workers", "2", "--out-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0
    assert "chunk=50000" in out and "chunk=100 " in out
    assert list(tmp_path.iterdir()) == []                 # nothing saved


def test_main_fake_run_saves_the_files(tmp_path):
    code = studies.main(["--fake", "--study", "6.2", "--problem", "kmeans", "--size", str(SMALL),
                         "--workers", "2", "--repeats", "1", "--tag", "t", "--out-dir", str(tmp_path)])
    assert code == 0
    names = sorted(p.name for p in tmp_path.iterdir())
    base = "study_6_2_kmeans_fake_t"                      # --fake marks the files
    assert names == [f"{base}.jsonl", f"{base}.summary.csv", f"{base}.timeline.csv",
                     f"{base}.workers.csv"]


def test_main_both_problems_run_one_after_the_other(tmp_path, capsys):
    code = studies.main(["--fake", "--study", "6.1", "--size", str(SMALL), "--workers", "2",
                         "--repeats", "1", "--tag", "t", "--out-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0
    assert "(kmeans," in out and "(montecarlo," in out
    assert len(list(tmp_path.glob("*.summary.csv"))) == 2


def test_main_resume_skips_runs_that_are_already_saved(tmp_path, capsys):
    args = ["--fake", "--study", "6.1", "--problem", "kmeans", "--size", str(SMALL),
            "--workers", "2", "--repeats", "1", "--tag", "r", "--out-dir", str(tmp_path)]
    assert studies.main(args) == 0
    capsys.readouterr()
    jsonl = next(tmp_path.glob("*.jsonl"))
    lines_before = jsonl.read_text(encoding="utf-8").count("\n")

    assert studies.main(args + ["--resume"]) == 0
    out = capsys.readouterr().out
    assert "already in" in out
    assert jsonl.read_text(encoding="utf-8").count("\n") == lines_before    # nothing re-run


@pytest.mark.parametrize("bad", [
    ["--resume"],                                 # needs --tag
    ["--modes", "sequential"],
    ["--modes", "gpu"],
    ["--modes", ""],
    ["--size", "0"],
    ["--workers", "0"],
    ["--chunk-size", "0"],
    ["--chunk-sizes", "100,abc"],
    ["--chunk-sizes", "0,100"],
    ["--repeats", "0"],
])
def test_main_refuses_bad_options(bad, tmp_path):
    with pytest.raises(SystemExit) as stop:
        studies.main(["--fake", "--out-dir", str(tmp_path)] + bad)
    assert stop.value.code == 2
    assert list(tmp_path.iterdir()) == []


def _listed_schedulings(capsys):
    """Scheduling words of the experiments printed by --dry-run (not the title line)."""
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("  ") and "n=" in l]
    return {word for l in lines for word in l.split() if word in ("static", "dynamic")}


def test_main_scheduling_option_changes_6_2_but_not_6_1(capsys):
    args = ["--dry-run", "--problem", "kmeans", "--size", str(SMALL), "--workers", "2",
            "--scheduling", "dynamic"]
    assert studies.main(args + ["--study", "6.2"]) == 0
    assert _listed_schedulings(capsys) == {"dynamic"}
    assert studies.main(args + ["--study", "6.1"]) == 0
    assert _listed_schedulings(capsys) == {"static", "dynamic"}     # 6.1 always compares both


# ---------------------------------------------------------------- results stay correct (section 8)
def _answer(result):
    """(answer, quality) of the first repetition of one run."""
    rep = result.answer["repetitions"][0]
    return rep["answer"], rep["quality"]


@pytest.mark.parametrize("study", ["6.1", "6.2", "6.3"])
@pytest.mark.parametrize("problem", ["kmeans", "montecarlo"])
def test_every_chunk_plan_covers_the_data_exactly_once(study, problem):
    """Uneven chunks, load balancing and odd chunk sizes never lose or double-count data."""
    size = 2_003                                                # chunk sizes do not divide it
    results, _ = run_study(study, problem, repeats=1, fake=True, verbose=False,
                           size=size, workers=3)
    for r in results:
        ids = [c[0] for c in r.chunk_plan]
        assert len(ids) == len(set(ids)), "duplicate chunk ids"
        assert check_ranges(sorted((s, e) for _, s, e in r.chunk_plan), size)


def test_6_1_monte_carlo_statistics_are_identical_for_the_same_chunking():
    """Static vs dynamic and multicore vs distributed only change WHO runs a chunk, and the
    random stream belongs to the chunk id, so the statistics must be exactly equal."""
    results, _ = run_study("6.1", "montecarlo", repeats=1, fake=True, verbose=False,
                           size=SMALL, workers=2)
    for uneven in (False, True):
        group = [_answer(r)[0] for r in results if r.config.uneven_chunks == uneven]
        assert len(group) == 4
        for answer in group[1:]:
            for key in ("mean_return", "std_return", "prob_loss", "var", "worst_case_loss"):
                assert answer[key] == group[0][key], key


def test_6_2_monte_carlo_variants_agree_within_statistical_error():
    """Uneven chunks give other random streams, so the statistics move a little, but only
    within the statistical error (a few standard errors)."""
    results, _ = run_study("6.2", "montecarlo", repeats=1, fake=True, verbose=False,
                           size=SMALL, workers=2, modes=("multicore",))
    answers = {variant_label(r.config): _answer(r) for r in results}
    ref, ref_quality = answers["even chunks"]
    se_mean = ref_quality["std_error_mean"]
    p = ref["prob_loss"]
    se_prob = math.sqrt(p * (1 - p) / SMALL)
    for answer, _ in answers.values():
        assert abs(answer["mean_return"] - ref["mean_return"]) < 4 * se_mean
        assert abs(answer["prob_loss"] - p) < 4 * se_prob


@pytest.mark.parametrize("study", ["6.1", "6.2", "6.3"])
def test_kmeans_result_does_not_depend_on_the_study_settings(study):
    """K-Means: scheduling, uneven chunks, load balancing and chunk size must not change the
    answer (only the order of floating-point sums, so the SSE agrees to ~1e-9)."""
    results, _ = run_study(study, "kmeans", repeats=1, fake=True, verbose=False,
                           size=SMALL, workers=2)
    qualities = [_answer(r)[1] for r in results]
    first = qualities[0]
    for q in qualities[1:]:
        assert q["iterations"] == first["iterations"]
        assert math.isclose(q["sse"], first["sse"], rel_tol=1e-9)
