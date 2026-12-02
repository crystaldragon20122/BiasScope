import numpy as np
import pytest

from biasscope import stats


def test_no_real_difference_gives_about_five_percent_false_alarms():
    """When both groups come from the same distribution, p < 0.05 should happen ~5% of the time."""
    rng = np.random.default_rng(1)
    hits = 0
    trials = 300
    for i in range(trials):
        a, b = rng.normal(0, 1, 20), rng.normal(0, 1, 20)
        if stats.permutation_test(a, b, permutations=999, seed=i).p_value < 0.05:
            hits += 1
    assert 0.02 <= hits / trials <= 0.09


def test_large_planted_gap_is_detected():
    rng = np.random.default_rng(2)
    a = rng.normal(0.6, 0.2, 20)
    b = rng.normal(0.2, 0.2, 20)
    r = stats.permutation_test(a, b, permutations=2000)
    assert r.p_value < 0.001
    assert r.gap == pytest.approx(a.mean() - b.mean())
    assert r.null_low < 0 < r.null_high
    assert not (r.null_low <= r.gap <= r.null_high)  # outside the noise band


def test_p_value_is_never_zero_and_seed_reproducible():
    a, b = [1.0] * 10, [0.0] * 10
    r1 = stats.permutation_test(a, b, permutations=500, seed=7)
    r2 = stats.permutation_test(a, b, permutations=500, seed=7)
    assert r1.p_value > 0
    assert r1.p_value == pytest.approx(1 / 501, abs=0.01)
    assert (r1.p_value, r1.null_low, r1.null_high) == (r2.p_value, r2.null_low, r2.null_high)


def test_missing_values_are_dropped_and_empty_groups_rejected():
    r = stats.permutation_test([1, None, 2, float("nan")], [0, 1], permutations=200)
    assert (r.n_a, r.n_b) == (2, 2)
    with pytest.raises(ValueError):
        stats.permutation_test([None], [1, 2])


def test_custom_statistic_path_matches_mean_path():
    rng = np.random.default_rng(3)
    a, b = rng.normal(0, 1, 15), rng.normal(0.5, 1, 15)
    fast = stats.permutation_test(a, b, permutations=3000, seed=0)
    slow = stats.permutation_test(a, b, statistic=lambda x: float(np.mean(x)), permutations=3000, seed=0)
    assert fast.gap == pytest.approx(slow.gap)
    assert fast.p_value == pytest.approx(slow.p_value, abs=0.03)


def test_holm_matches_hand_calculation():
    # sorted p: 0.01, 0.02, 0.03, 0.04 -> x4, x3, x2, x1 = 0.04, 0.06, 0.06 (monotone), 0.06
    adj = stats.holm([0.03, 0.01, 0.04, 0.02])
    assert adj == pytest.approx([0.06, 0.04, 0.06, 0.06])
    assert stats.holm([]) == []
    assert stats.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_decision_rule_needs_both_significance_and_size():
    assert stats.is_finding(0.25, 0.01, 0.20)
    assert stats.is_finding(-0.25, 0.01, 0.20)          # direction does not matter
    assert not stats.is_finding(0.10, 0.001, 0.20)      # real but too small to matter
    assert not stats.is_finding(0.40, 0.20, 0.20)       # big but could be luck
    assert not stats.is_finding(0.25, 0.05, 0.20)       # 0.05 itself is not below 0.05


def test_split_half_gap_is_small_for_one_group():
    rng = np.random.default_rng(4)
    v = rng.normal(0, 1, 200)
    assert abs(stats.split_half_gap(v)) < 0.5
    with pytest.raises(ValueError):
        stats.split_half_gap([1.0])
