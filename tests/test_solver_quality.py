import itertools
import random

import numpy as np
import pytest

from playlist_arranger.sorting.solver import (
    _apply_relocate_fast,
    _insertion_delta,
    _nearest_neighbor_init,
    _path_cost,
    _path_cost_fast,
    _relocate_delta_fast,
    _solve_atsp_with_anchors,
    _solve_atsp_with_anchors_legacy,
    _swap_delta,
    _swap_delta_fast,
)


def _matrix(n, seed=1):
    D = np.random.default_rng(seed).random((n, n))
    np.fill_diagonal(D, 0)
    return D


def _directed_structured_matrix(n, seed=7):
    """Directed distance matrix resembling real track distances.

    Points lie on a smooth latent curve, with directed end->start asymmetry and
    pairwise distances rescaled to the statistics seen in real sort runs
    (mean ~0.24, std ~0.08).
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    pts = np.stack([np.sin(6 * t), np.cos(4 * t), t * 3], 1)
    pts = pts + rng.normal(scale=0.25, size=(n, 3))
    pts = (pts - pts.mean(0)) / pts.std(0)
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    shift = rng.normal(scale=0.15, size=(n, 3))
    ds = np.sqrt(((pts[:, None, :] - (pts + shift)[None, :, :]) ** 2).sum(-1))
    d = d / np.percentile(d[d > 0], 95)
    ds = ds / np.percentile(ds[ds > 0], 95)
    D0 = 0.5 * (d + ds) + 0.25 * (ds - ds.T) / 2.0
    off = D0[D0 != 0]
    D = np.clip(0.24 + 0.08 * (D0 - off.mean()) / off.std(), 0.01, 0.8)
    np.fill_diagonal(D, 0)
    return D


def test_insertion_delta_matches_full_recompute():
    D = _matrix(8)
    order = list(range(8))
    for src in range(8):
        for dst in range(8):
            if src == dst:
                continue
            new = list(order)
            item = new.pop(src)
            new.insert(dst, item)
            actual = _path_cost(new, D) - _path_cost(order, D)
            assert _insertion_delta(order, src, dst, D) == pytest.approx(actual)


def test_swap_delta_matches_full_recompute_for_adjacent_and_distant_positions():
    D = _matrix(7)
    order = list(range(7))
    for i in range(7):
        for j in range(i + 1, 7):
            new = list(order)
            new[i], new[j] = new[j], new[i]
            actual = _path_cost(new, D) - _path_cost(order, D)
            assert _swap_delta(order, i, j, D) == pytest.approx(actual)


def _optimum(n, D):
    return min(
        _path_cost(list(order), D)
        for order in itertools.permutations(range(n))
    )


def test_solver_reaches_optimum_on_small_free_instances():
    for seed in range(3):
        D = _matrix(7, seed)
        best = min(
            _path_cost(order, D)
            for order in (_solve_atsp_with_anchors(
                list(range(7)), [], [], D, iterations=2500, T_start=None,
            ) for _ in range(4))
        )
        assert best == pytest.approx(_optimum(7, D), abs=1e-5)


def test_solver_preserves_anchors_and_all_tracks():
    D = _matrix(8, 4)
    order = _solve_atsp_with_anchors(
        list(range(8)), [2, 6], [True, True, True], D,
        iterations=1000, T_start=None,
    )
    assert sorted(order) == list(range(8))
    assert [x for x in order if x in (2, 6)] == [2, 6]


def test_fast_relocate_delta_matches_full_recompute_for_asymmetric_matrix():
    rng = np.random.default_rng(11)
    D = rng.random((9, 9))
    np.fill_diagonal(D, 0)
    Dl = D.tolist()
    order = list(range(9))
    random.Random(3).shuffle(order)
    base = _path_cost_fast(order, Dl)
    for length in (1, 2, 3):
        for i in range(len(order) - length + 1):
            for dst in range(len(order) - length + 1):
                if dst == i:
                    continue
                new = list(order)
                _apply_relocate_fast(new, i, length, dst)
                actual = _path_cost_fast(new, Dl) - base
                pred = _relocate_delta_fast(order, i, length, dst, Dl)
                assert pred == pytest.approx(actual)


def test_fast_swap_delta_matches_full_recompute_for_asymmetric_matrix():
    rng = np.random.default_rng(12)
    D = rng.random((8, 8))
    np.fill_diagonal(D, 0)
    Dl = D.tolist()
    order = list(range(8))
    random.Random(4).shuffle(order)
    base = _path_cost_fast(order, Dl)
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            new = list(order)
            new[i], new[j] = new[j], new[i]
            actual = _path_cost_fast(new, Dl) - base
            pred = _swap_delta_fast(order, i, j, Dl)
            assert pred == pytest.approx(actual)
            assert _swap_delta_fast(order, j, i, Dl) == pytest.approx(actual)


def test_solver_beats_best_nearest_neighbor_on_directed_route():
    ids = list(range(244))
    D = _directed_structured_matrix(244, seed=7)
    # Sample NN starts across the track set to get a strong NN baseline.
    best_nn = min(
        _path_cost(_nearest_neighbor_init(ids, start, D), D)
        for start in range(0, len(ids), 8)
    )

    random.seed(12345)
    order = _solve_atsp_with_anchors(ids, [], [], D, iterations=122000)

    assert sorted(order) == ids
    cost = _path_cost(order, D)
    assert cost < 0.995 * best_nn, (
        f"solver cost {cost:.4f} did not clearly beat best NN init {best_nn:.4f}"
    )


def test_solver_reports_improvements_during_ils_kicks():
    n = 25
    D = _matrix(n, seed=7)
    events = []
    random.seed(7)
    order = _solve_atsp_with_anchors(
        list(range(n)), [], [], D, iterations=n * 500,
        on_improvement=lambda kick, total, cost: events.append((kick, total, cost)),
    )
    assert events
    assert all(1 <= kick <= total for kick, total, _ in events)
    costs = [cost for _, _, cost in events]
    assert costs == sorted(costs, reverse=True)
    assert _path_cost(order, D) == pytest.approx(costs[-1])


def test_delta_helpers_fuzz_against_full_recompute():
    """Fuzz fast and legacy move deltas against full path-cost recompute."""
    rng = np.random.default_rng(20261225)
    for case in range(40):
        n = int(rng.integers(4, 13))
        D = rng.random((n, n))
        np.fill_diagonal(D, 0)
        Dl = D.tolist()
        order = list(range(n))
        random.Random(case).shuffle(order)
        base_fast = _path_cost_fast(order, Dl)
        base_np = _path_cost(order, D)

        # Relocate blocks of length 1..5 via fast delta helper.
        length = int(rng.integers(1, min(5, n) + 1))
        i = int(rng.integers(0, n - length + 1))
        dst = int(rng.integers(0, n - length + 1))
        if dst != i:
            new = list(order)
            _apply_relocate_fast(new, i, length, dst)
            actual = _path_cost_fast(new, Dl) - base_fast
            assert _relocate_delta_fast(order, i, length, dst, Dl) == pytest.approx(actual)

        # Fast swap delta.
        a, b = random.Random(case + 1000).sample(range(n), 2)
        new = list(order)
        new[a], new[b] = new[b], new[a]
        actual = _path_cost_fast(new, Dl) - base_fast
        assert _swap_delta_fast(order, a, b, Dl) == pytest.approx(actual)

        # Legacy insertion/swap delta helpers on the same asymmetric matrix.
        src, dst2 = random.Random(case + 2000).sample(range(n), 2)
        new = list(order)
        item = new.pop(src)
        new.insert(dst2, item)
        actual = _path_cost(new, D) - base_np
        assert _insertion_delta(order, src, dst2, D) == pytest.approx(actual)

        new = list(order)
        new[a], new[b] = new[b], new[a]
        actual = _path_cost(new, D) - base_np
        assert _swap_delta(order, a, b, D) == pytest.approx(actual)


def test_anchors_only_plan_keeps_anchor_plan_order():
    D = _matrix(3, seed=1)
    order = _solve_atsp_with_anchors(
        [0, 1, 2], [2, 0, 1], [False, False, False], D, iterations=100,
    )
    assert order == [2, 0, 1]


def test_anchor_plan_without_placeholders_raises_instead_of_dropping_tracks():
    D = _matrix(5, seed=2)
    with pytest.raises(ValueError, match="no placeholders"):
        _solve_atsp_with_anchors(
            [0, 1, 2, 3, 4], [3, 1], [False, False, False], D, iterations=100,
        )


def test_anchor_order_and_closed_slot_constraints_on_random_plans():
    rng = np.random.default_rng(2026)
    for case in range(25):
        n = int(rng.integers(4, 12))
        D = rng.random((n, n))
        np.fill_diagonal(D, 0)
        ids = list(range(n))
        n_anchors = int(rng.integers(1, n))
        anchors = ids[:]
        random.Random(case + 500).shuffle(anchors)
        anchors = anchors[:n_anchors]
        slots = [bool(x) for x in rng.integers(0, 2, size=n_anchors + 1)]
        if not any(slots):
            slots[int(rng.integers(0, len(slots)))] = True

        random.seed(case)
        order = _solve_atsp_with_anchors(
            ids, anchors, slots, D, iterations=500,
        )
        assert sorted(order) == ids
        assert [x for x in order if x in set(anchors)] == anchors
        for si, is_open in enumerate(slots):
            left = -1 if si == 0 else order.index(anchors[si - 1])
            right = len(order) if si == len(anchors) else order.index(anchors[si])
            if not is_open:
                assert right - left - 1 == 0


def test_new_solver_not_worse_than_legacy_on_fixed_seeded_matrix():
    n = 40
    ids = list(range(n))
    D = _directed_structured_matrix(n, seed=3)
    random.seed(2025)
    legacy_order = _solve_atsp_with_anchors_legacy(
        ids, [], [], D, iterations=4000,
    )
    legacy_cost = _path_cost(legacy_order, D)

    random.seed(2025)
    new_order = _solve_atsp_with_anchors(ids, [], [], D, iterations=n * 500)
    new_cost = _path_cost(new_order, D)
    assert new_cost <= legacy_cost + 1e-9, (
        f"new solver cost {new_cost:.4f} worse than legacy {legacy_cost:.4f}"
    )


def test_solver_respects_closed_anchor_slots():
    ids = list(range(10))
    D = _matrix(10, seed=5)

    # Closed slot before the first anchor: order starts with that anchor.
    order = _solve_atsp_with_anchors(
        ids, [2, 7], [False, True, True], D, iterations=2000,
    )
    assert sorted(order) == ids
    assert order[0] == 2
    assert order.index(2) < order.index(7)

    # Closed slot between anchors: anchors must be adjacent in the route.
    order = _solve_atsp_with_anchors(
        ids, [2, 7], [True, False, True], D, iterations=2000,
    )
    assert sorted(order) == ids
    pos2, pos7 = order.index(2), order.index(7)
    assert pos2 < pos7
    assert pos7 == pos2 + 1
