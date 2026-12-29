"""Level 0 statistics: the variance decomposition, the mean-adapter control, and the
behavioural conditions.

The Gram-based formulas are checked against a plain ANOVA on explicit vectors -- every
identity in level0.py trades a materialised d_out x d_in matrix for an inner product, and
that trade has to be exact rather than close.
"""

import numpy as np
import pytest

from t2l_analysis import level0
from t2l_analysis.level0 import TaskScores


def vectors_to_gram(X: np.ndarray) -> np.ndarray:
    return X @ X.T


def explicit_ss(X: np.ndarray, labels) -> tuple[float, float]:
    grand = X.mean(axis=0)
    ss_total = float(((X - grand) ** 2).sum())
    ss_within = 0.0
    for g in set(labels):
        rows = X[[i for i, x in enumerate(labels) if x == g]]
        ss_within += float(((rows - rows.mean(axis=0)) ** 2).sum())
    return ss_total, ss_within


def test_sums_of_squares_match_a_plain_anova_on_the_vectors():
    rng = np.random.default_rng(0)
    labels = ["a", "a", "a", "b", "b", "b", "c", "c", "c"]
    X = rng.normal(size=(9, 12)) + np.repeat(rng.normal(size=(3, 12)), 3, axis=0)
    ss = level0.sums_of_squares(vectors_to_gram(X), labels)
    total, within = explicit_ss(X, labels)
    assert ss["ss_total"] == pytest.approx(total)
    assert ss["ss_within"] == pytest.approx(within)
    assert ss["ss_between"] == pytest.approx(total - within)
    assert ss["n"] == 9 and ss["n_groups"] == 3


def test_identical_adapters_within_a_task_give_icc_one():
    """The ceiling case: ΔW is determined by which task was asked for and nothing else."""
    rng = np.random.default_rng(1)
    means = rng.normal(size=(4, 6))
    X = np.repeat(means, 5, axis=0)
    labels = [t for t in range(4) for _ in range(5)]
    stats = level0.icc(vectors_to_gram(X), labels)
    assert stats["icc"] == pytest.approx(1.0)
    assert stats["ss_within"] == pytest.approx(0.0, abs=1e-9)


def test_no_between_task_structure_gives_a_non_positive_icc_reported_unclipped():
    """Every group holds the same set of vectors, so group means coincide exactly and the
    between-task variance component is zero or negative. Clipping to 0 would hide the
    distinction between 'no signal' and 'signal below the noise floor'."""
    rng = np.random.default_rng(2)
    block = rng.normal(size=(5, 6))
    X = np.vstack([block, block, block])
    labels = [t for t in range(3) for _ in range(5)]
    stats = level0.icc(vectors_to_gram(X), labels)
    assert stats["ss_between"] == pytest.approx(0.0, abs=1e-9)
    assert stats["icc"] < 0


def test_icc_uses_the_unbiased_component_and_reports_the_raw_share_alongside():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(20, 8))
    labels = [t for t in range(4) for _ in range(5)]
    stats = level0.icc(vectors_to_gram(X), labels)
    assert stats["variance_share"] > stats["icc"]          # raw scatter ratio is upward-biased
    assert stats["k0"] == pytest.approx(5.0)               # balanced design


def test_icc_is_undefined_rather_than_wrong_when_a_design_cannot_support_it():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(3, 5))
    assert np.isnan(level0.icc(vectors_to_gram(X), ["a", "b", "c"])["icc"])   # no within df
    assert np.isnan(level0.icc(vectors_to_gram(X), ["a", "a", "a"])["icc"])   # no between df


def test_sums_of_squares_refuses_a_label_count_that_does_not_match_the_gram():
    rng = np.random.default_rng(5)
    G = vectors_to_gram(rng.normal(size=(4, 3)))
    with pytest.raises(ValueError, match="labels for a 4x4 gram"):
        level0.sums_of_squares(G, ["a", "b"])


def test_mean_adapter_deviation_matches_the_explicit_distances():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(7, 9))
    dev = level0.mean_adapter_deviation(vectors_to_gram(X))
    mean = X.mean(axis=0)
    expected = np.linalg.norm(X - mean, axis=1) / np.linalg.norm(mean)
    assert np.allclose(dev["ratio"], expected)
    assert dev["mean_norm"] == pytest.approx(float(np.linalg.norm(mean)))


def test_a_constant_adapter_family_deviates_from_its_mean_by_zero():
    """The collapse hypothesis in its extreme form -- one adapter, no conditioning at all."""
    X = np.tile(np.arange(6, dtype=float), (5, 1))
    dev = level0.mean_adapter_deviation(vectors_to_gram(X))
    assert np.allclose(dev["ratio"], 0.0, atol=1e-9)


def test_per_slot_report_is_one_row_per_slot_in_depth_order():
    rng = np.random.default_rng(7)
    labels = [t for t in range(3) for _ in range(4)]
    grams = {(1, "v_proj"): vectors_to_gram(rng.normal(size=(12, 5))),
             (0, "q_proj"): vectors_to_gram(rng.normal(size=(12, 5)))}
    rows = level0.per_slot_report(grams, labels)
    assert [(r["layer"], r["module"]) for r in rows] == [(0, "q_proj"), (1, "v_proj")]
    assert all(np.isfinite(r["icc"]) for r in rows)


def test_the_permutation_null_sits_at_zero_when_the_grouping_is_destroyed():
    """Shuffling labels holds the adapters and their geometry fixed and kills only the
    correspondence to tasks, so whatever the estimator still reports is what it reports on
    structure that is not there."""
    rng = np.random.default_rng(8)
    means = rng.normal(size=(5, 10)) * 4
    X = np.repeat(means, 6, axis=0) + rng.normal(size=(30, 10))
    labels = [t for t in range(5) for _ in range(6)]
    out = level0.icc_permutation_null(vectors_to_gram(X), labels, n_perm=200, seed=1)

    assert out["observed"] > 0.5
    assert abs(out["null_mean"]) < 0.1
    assert out["observed"] > out["null_max"]
    assert out["p"] == pytest.approx(1 / 201)


def test_the_permutation_null_cannot_report_a_p_value_of_exactly_zero():
    rng = np.random.default_rng(9)
    X = rng.normal(size=(20, 6))
    labels = [t for t in range(4) for _ in range(5)]
    out = level0.icc_permutation_null(vectors_to_gram(X), labels, n_perm=50, seed=2)
    assert out["p"] >= 1 / 51
    assert 0.0 < out["p"] <= 1.0


# -- behavioural conditions ------------------------------------------------


def test_the_swap_is_a_derangement_so_no_task_keeps_its_own_description():
    names = [f"task{i}" for i in range(8)]
    swap = level0.swapped_assignment(names, seed=7)
    assert set(swap) == set(names) and set(swap.values()) == set(names)
    assert all(k != v for k, v in swap.items())
    assert swap == level0.swapped_assignment(names, seed=7)          # deterministic
    assert swap != level0.swapped_assignment(names, seed=8)


def test_a_swap_needs_at_least_two_tasks():
    with pytest.raises(ValueError, match="at least two tasks"):
        level0.swapped_assignment(["only"])


def test_conditions_give_each_task_a_real_paraphrase_and_someone_elses_description():
    descs = {f"t{i}": [f"t{i} description one", f"t{i} description two"] for i in range(5)}
    sets = level0.conditions(descs, gibberish=["qwepra#/.sd", "ggggg"], seed=3)
    for task, cond in sets.items():
        assert cond.aligned != cond.paraphrase
        assert cond.aligned in descs[task] and cond.paraphrase in descs[task]
        assert cond.swapped not in descs[task]
        assert cond.random in ("qwepra#/.sd", "ggggg")
        assert cond.null == "Solve the task."
        assert set(cond.as_dict()) == set(level0.CONDITIONS)


def test_a_task_with_one_description_cannot_support_the_paraphrase_condition():
    with pytest.raises(ValueError, match="paraphrase needs 2"):
        level0.conditions({"a": ["only one"], "b": ["x", "y"]}, gibberish=["z"])


def test_random_descriptions_come_from_the_checkpoints_own_probes():
    """Upstream monitored the released checkpoint against these exact strings during
    training, which makes them the canonical gibberish rather than an invented set."""
    import argparse

    args = argparse.Namespace(additional_eval_descs=["dogs;cats;bananas;", "ggggggg"])
    assert level0.random_descriptions(args) == ["dogs;cats;bananas;", "ggggggg"]
    with pytest.raises(ValueError, match="additional_eval_descs"):
        level0.random_descriptions(argparse.Namespace(additional_eval_descs=[]))


def test_description_sampling_is_stable_deduplicated_and_spread_over_the_list():
    descs = [f"d{i}" for i in range(50)] + ["d0"]
    picked = level0.sample_descriptions(descs, k=8, seed=11, task="boolq")
    assert len(set(picked)) == 8
    assert picked == level0.sample_descriptions(descs, k=8, seed=11, task="boolq")
    assert picked != level0.sample_descriptions(descs, k=8, seed=11, task="piqa")
    assert picked != descs[:8]                    # a head slice understates within-task spread
    with pytest.raises(ValueError, match="asked for 60"):
        level0.sample_descriptions(descs, k=60, seed=11, task="boolq")


# -- the rho statistic -----------------------------------------------------


def test_rho_is_the_description_share_of_the_available_adaptation():
    row = TaskScores(task="a", aligned=70.0, swapped=60.0, base=50.0, oracle=80.0)
    assert row.headroom == pytest.approx(30.0)
    assert level0.rho(row) == pytest.approx(10.0 / 30.0)


def test_rho_is_undefined_without_an_oracle_or_with_no_headroom():
    assert np.isnan(level0.rho(TaskScores(task="a", aligned=70, swapped=60, base=50)))
    assert np.isnan(level0.rho(
        TaskScores(task="a", aligned=70, swapped=60, base=50, oracle=50)))


def test_headroom_filter_separates_tasks_whose_denominator_cannot_carry_a_ratio():
    rows = [TaskScores("wide", 70, 60, 50, oracle=80),
            TaskScores("narrow", 70, 69, 79, oracle=80),
            TaskScores("no_oracle", 70, 60, 50)]
    keep, drop = level0.headroom_filter(rows, min_headroom_pts=5.0)
    assert [r.task for r in keep] == ["wide"]
    assert [r.task for r in drop] == ["narrow", "no_oracle"]


def test_pooled_rho_is_the_ratio_of_means_not_the_mean_of_ratios():
    """A task with a 1-point headroom would otherwise count as much as one with 30 and drag
    the estimate around by its own noise."""
    rows = [TaskScores("wide", 70, 60, 50, oracle=80),      # rho = 10/30
            TaskScores("narrow", 70.5, 70, 79, oracle=80)]  # rho = 0.5/1 = 0.5
    mean_of_ratios = float(np.mean([level0.rho(r) for r in rows]))
    assert level0.pooled_rho(rows) == pytest.approx((10 + 0.5) / (30 + 1))
    assert level0.pooled_rho(rows) != pytest.approx(mean_of_ratios)


def test_the_bootstrap_resamples_tasks_and_brackets_its_own_point_estimate():
    rows = [TaskScores(f"t{i}", 70 + i, 60 + i, 50, oracle=80) for i in range(12)]
    out = level0.bootstrap_over_tasks(rows, level0.pooled_rho, n_boot=500, seed=5)
    assert out["lo"] <= out["point"] <= out["hi"]
    assert out["n_tasks"] == 12
    again = level0.bootstrap_over_tasks(rows, level0.pooled_rho, n_boot=500, seed=5)
    assert again["lo"] == out["lo"] and again["hi"] == out["hi"]


def test_a_single_task_gets_no_interval_rather_than_a_fake_one():
    out = level0.bootstrap_over_tasks([TaskScores("t", 70, 60, 50, oracle=80)],
                                      level0.pooled_rho, n_boot=100)
    assert np.isnan(out["lo"]) and np.isnan(out["hi"])


def test_paired_difference_pairs_by_task_and_finds_a_consistent_shift():
    """Task accuracies span 30 points while the effect is 5, so only pairing can see it."""
    jitter = [0.4, -0.3, 0.2, -0.5, 0.1, 0.3, -0.2, 0.5, -0.1, -0.4]
    rows = [TaskScores(f"t{i}", aligned=60 + 3 * i + jitter[i], swapped=55 + 3 * i, base=40)
            for i in range(10)]
    out = level0.paired_difference(rows, "aligned", "swapped", n_boot=500, seed=2)
    assert out["n_tasks"] == 10
    assert out["mean_diff"] == pytest.approx(5.0)
    assert out["t_p"] < 1e-6                      # between-task spread is paired away
    assert out["lo"] <= 5.0 <= out["hi"]


def test_paired_difference_skips_tasks_missing_a_condition():
    rows = [TaskScores("a", aligned=60, swapped=50, base=40, null=45),
            TaskScores("b", aligned=60, swapped=50, base=40)]
    assert level0.paired_difference(rows, "aligned", "null")["n_tasks"] == 1


def test_identical_conditions_have_no_signed_rank_and_say_so():
    rows = [TaskScores(f"t{i}", aligned=60, swapped=60, base=40) for i in range(6)]
    out = level0.paired_difference(rows, "aligned", "swapped", n_boot=100)
    assert out["mean_diff"] == 0.0
    assert np.isnan(out["wilcoxon_p"])


def test_the_reading_table_is_committed_in_code_for_all_four_cells():
    assert "Level 1" in level0.read_result(0.8, 0.001)
    assert "measurement problem" in level0.read_result(0.8, 0.4)
    assert "debug" in level0.read_result(0.05, 0.001)
    assert "vestigial" in level0.read_result(0.05, 0.4)


def test_condition_descriptions_gives_each_condition_several_disjoint_descriptions():
    """One description per condition is underpowered: paired across-task spread on SNI is
    ~10 points against an effect of a couple, so per-condition noise has to be averaged too."""
    descs = {f"t{i}": [f"t{i} d{j}" for j in range(20)] for i in range(5)}
    out = level0.condition_descriptions(descs, gibberish=["gib1", "gib2"], k=3, seed=4)
    for task, cond in out.items():
        assert len(cond["aligned"]) == 3 and len(cond["paraphrase"]) == 3
        assert set(cond["aligned"]).isdisjoint(cond["paraphrase"])
        assert set(cond["aligned"]) <= set(descs[task])
        assert set(cond["swapped"]).isdisjoint(descs[task])
        assert cond["null"] == ["Solve the task."]      # deterministic, one is enough
        assert set(cond["random"]) <= {"gib1", "gib2"}


def test_condition_descriptions_is_deterministic_and_still_a_derangement():
    descs = {f"t{i}": [f"t{i} d{j}" for j in range(10)] for i in range(6)}
    a = level0.condition_descriptions(descs, ["g"], k=2, seed=9)
    assert a == level0.condition_descriptions(descs, ["g"], k=2, seed=9)
    assert a != level0.condition_descriptions(descs, ["g"], k=2, seed=10)
    for task, cond in a.items():
        assert all(not d.startswith(task + " ") for d in cond["swapped"])


def test_a_task_too_thin_for_the_paraphrase_condition_is_refused():
    with pytest.raises(ValueError, match="paraphrase needs 2"):
        level0.condition_descriptions({"a": ["only"], "b": ["x", "y"]}, ["g"], k=3)


# -- value-pinning assertions ----------------------------------------------


def test_icc_handles_an_unbalanced_design_with_the_right_k0():
    """Every earlier fixture was balanced, where k0 == n/k exactly -- so the correction that
    makes k0 right for unequal groups was free to be wrong."""
    rng = np.random.default_rng(20)
    X = rng.normal(size=(12, 6))
    labels = ["a"] * 2 + ["b"] * 3 + ["c"] * 7
    stats = level0.icc(vectors_to_gram(X), labels)
    assert stats["group_sizes"] == [2, 3, 7]
    assert stats["k0"] == pytest.approx(3.416667, rel=1e-5)      # naive n/k would give 4.0
    total, within = explicit_ss(X, labels)
    assert stats["variance_share"] == pytest.approx((total - within) / total)


def test_the_permutation_p_value_counts_ties_so_a_structureless_gram_is_not_significant():
    """With `>` instead of `>=`, a Gram with zero task structure -- where every permutation
    gives the identical ICC -- reports p = 1/(n+1) and looks decisively significant."""
    labels = [t for t in range(4) for _ in range(5)]
    out = level0.icc_permutation_null(np.eye(20), labels, n_perm=50, seed=3)
    assert out["p"] == pytest.approx(1.0)


def test_the_bootstrap_interval_has_width_when_the_tasks_actually_differ():
    """The old fixture made pooled_rho exactly 1/3 in every resample, so the interval was a
    point and `lo <= point <= hi` was x <= x <= x."""
    rows = [TaskScores(f"t{i}", aligned=60 + 2 * i, swapped=58, base=40,
                       oracle=48 + 2 * i) for i in range(14)]
    wide = level0.bootstrap_over_tasks(rows, level0.pooled_rho, n_boot=600, seed=3)
    tight = level0.bootstrap_over_tasks(rows, level0.pooled_rho, n_boot=600, seed=3, alpha=0.2)
    assert wide["hi"] > wide["lo"]
    assert tight["hi"] < wide["hi"] and tight["lo"] > wide["lo"]


def test_a_task_exactly_on_the_headroom_threshold_is_kept():
    rows = [TaskScores("edge", 70, 60, 50, oracle=55)]           # headroom exactly 5.0
    keep, drop = level0.headroom_filter(rows, min_headroom_pts=5.0)
    assert [r.task for r in keep] == ["edge"] and not drop


def test_per_slot_report_carries_the_icc_itself_not_a_neighbouring_statistic():
    rng = np.random.default_rng(21)
    labels = [t for t in range(3) for _ in range(4)]
    grams = {(0, "q_proj"): vectors_to_gram(rng.normal(size=(12, 5)))}
    row = level0.per_slot_report(grams, labels)[0]
    stats = level0.icc(grams[(0, "q_proj")], labels)
    assert row["icc"] == pytest.approx(stats["icc"])
    assert row["icc"] != pytest.approx(stats["variance_share"])
    assert row["median_deviation_ratio"] == pytest.approx(
        level0.mean_adapter_deviation(grams[(0, "q_proj")])["median_ratio"])


def test_the_reading_thresholds_are_where_they_are_pre_committed_to_be():
    assert "Level 1" in level0.read_result(0.50, 0.001)
    assert "vestigial" in level0.read_result(0.4999, 0.4)
    assert level0.read_result(0.8, 0.049) != level0.read_result(0.8, 0.051)


def test_a_missing_behavioural_test_is_unreadable_rather_than_read_as_no_effect():
    assert "UNREADABLE" in level0.read_result(0.8247, float("nan"))


def test_the_deviation_report_distinguishes_its_median_from_its_mean():
    X = np.vstack([np.zeros((6, 4)), np.full((1, 4), 50.0)])     # one far outlier
    dev = level0.mean_adapter_deviation(vectors_to_gram(X))
    assert dev["median_ratio"] < dev["mean_ratio"]
    mean = X.mean(axis=0)
    assert np.allclose(dev["deviation_norm"], np.linalg.norm(X - mean, axis=1))
