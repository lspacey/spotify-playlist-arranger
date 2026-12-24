"""Simulated Annealing ATSP solver with anchors.

All UI-agnostic: accepts a plain ``on_progress(str) -> None`` callback for
logging and reads SA parameters from ``config.load_settings()`` at call time.
"""

import math
import random
import copy
import logging

import numpy as np

from playlist_arranger.sorting.distance import (
    ScoringConfig,
    ScoringModel,
    _load_embedding,
    _SORTING_CACHE,
    _compute_distance_stats,
    _dump_distance_csv,
    _render_distance_histogram,
    build_scoring_model,
    scoring_input_identity,
)
from playlist_arranger.sorting.anchors import _load_anchors_file

logger = logging.getLogger(__name__)

# ── Shared state for diagnostics (read by UI after solver returns) ───────────
_LAST_DISTANCE_HISTOGRAM_PATH: str | None = None
_LAST_SCORING_DIAGNOSTICS: dict | None = None


def get_last_scoring_diagnostics() -> dict | None:
    """Per-component sensitivity for the most recent completed sort."""
    return _LAST_SCORING_DIAGNOSTICS


def _update_last_histogram_path(path: str | None) -> None:
    global _LAST_DISTANCE_HISTOGRAM_PATH
    _LAST_DISTANCE_HISTOGRAM_PATH = path


def get_last_histogram_path() -> str | None:
    """Return the last histogram PNG path, or None if none was generated.

    Called from ``smart_sorting.py`` after ``_run_smart_sorting`` returns.
    """
    return _LAST_DISTANCE_HISTOGRAM_PATH


def _path_cost(order: list, D) -> float:
    return sum(D[order[i], order[i + 1]] for i in range(len(order) - 1))


def _reversal_delta(order: list, i: int, j: int, D) -> float:
    """Return the cost change if the segment order[i:j+1] is reversed.

    This is O(j-i) — proportional to the span length — and avoids the
    O(n) full _path_cost() recomputation.

    Handles edge cases: i==0 (no left boundary edge), j==len(order)-1
    (no right boundary edge).
    """
    old_cost = 0.0
    new_cost = 0.0

    # Boundary edges
    if i > 0:
        old_cost += D[order[i - 1], order[i]]
        new_cost += D[order[i - 1], order[j]]
    if j < len(order) - 1:
        old_cost += D[order[j], order[j + 1]]
        new_cost += D[order[i], order[j + 1]]

    # Internal segment edges
    for k in range(i, j):
        old_cost += D[order[k], order[k + 1]]
        new_cost += D[order[k + 1], order[k]]

    return new_cost - old_cost


def _inter_slot_move_delta(
    si: int, idx: int, sj: int, ins: int, tid,
    cur_order: list, D,
    slot_contents: list, anchors: list,
) -> tuple[float, list]:
    """Compute the delta cost of moving *tid* from slot si[idx] to slot sj[ins].

    Returns (delta, new_order).  *cur_order* is NOT mutated; a new list
    is returned.  *slot_contents* is NOT mutated.

    The cost change involves at most 6 edges: removal of tid from its
    source slot (2 edges lost, 1 new), and insertion at the destination
    slot (1 edge lost, 2 new).
    """
    n_slots = len(anchors) + 1

    def _slot_global_range(si_local: int) -> tuple[int, int]:
        """Return (start, end_exclusive) global indices for slot *si_local*."""
        pos = 0
        for s in range(si_local):
            pos += len(slot_contents[s]) + (1 if s < len(anchors) else 0)
        return pos, pos + len(slot_contents[si_local])

    src_start, _ = _slot_global_range(si)
    src_pos = src_start + idx
    dst_start, _ = _slot_global_range(sj)
    dst_pos = dst_start + ins

    old_edges = 0.0
    new_edges = 0.0

    # ── Source removal ─────────────────────────────────────────────────
    prev_src = cur_order[src_pos - 1] if src_pos > 0 else None
    next_src = cur_order[src_pos + 1] if src_pos < len(cur_order) - 1 else None
    if prev_src is not None:
        old_edges += D[prev_src, tid]
    if next_src is not None:
        old_edges += D[tid, next_src]
    if prev_src is not None and next_src is not None:
        new_edges += D[prev_src, next_src]

    # ── Build new order ────────────────────────────────────────────────
    new_order = list(cur_order)
    new_order.pop(src_pos)
    # Adjust dst_pos if the removal shifted the destination
    actual_dst = dst_pos if dst_pos <= src_pos else dst_pos - 1
    new_order.insert(actual_dst, tid)

    # ── Destination insertion ──────────────────────────────────────────
    prev_dst = new_order[actual_dst - 1] if actual_dst > 0 else None
    next_dst = new_order[actual_dst + 1] if actual_dst < len(new_order) - 1 else None
    if prev_dst is not None and next_dst is not None:
        old_edges += D[prev_dst, next_dst]
    if prev_dst is not None:
        new_edges += D[prev_dst, tid]
    if next_dst is not None:
        new_edges += D[tid, next_dst]

    return new_edges - old_edges, new_order


def _nearest_neighbor_init(free_ids: list, start: int, D) -> list:
    if not free_ids:
        return []
    remaining = set(free_ids)
    current = start
    path = []
    while remaining:
        best = min(remaining, key=lambda x: D[current, x])
        path.append(best)
        remaining.discard(best)
        current = best
    return path


def _solve_atsp_with_anchors_legacy(
    all_ids, anchors, slots, D, iterations=None, T_start=1.0, T_end=1e-4
):
    """Simulated annealing ATSP solver that respects anchor constraints."""
    n = len(all_ids)
    if iterations is None:
        iterations = max(n * 500, 5000)

    free_ids = [x for x in all_ids if x not in set(anchors)]

    if not anchors:
        if not free_ids:
            return all_ids
        shuffled = list(free_ids)
        random.shuffle(shuffled)
        if random.random() < 0.5:
            order = _nearest_neighbor_init(shuffled[1:], shuffled[0], D)
            order = [shuffled[0]] + order
        else:
            order = shuffled
        current_cost = _path_cost(order, D)
        best_order = list(order)
        best_cost = current_cost
        cooling = (T_end / T_start) ** (1.0 / max(iterations, 1))
        T = T_start
        for it in range(iterations):
            if len(order) < 2:
                break
            i, j = sorted(random.sample(range(len(order)), 2))
            # Delta cost: only compute the cost change of the reversal,
            # not the entire path.  O(j-i) instead of O(n).
            delta = _reversal_delta(order, i, j, D)
            if delta < 0 or random.random() < math.exp(-delta / T):
                order[i : j + 1] = order[i : j + 1][::-1]
                current_cost += delta
                if current_cost < best_cost:
                    best_order = list(order)
                    best_cost = current_cost
            # If rejected, do nothing (order is unchanged)
            T *= cooling
            # Periodic full-cost recomputation to prevent float drift
            if it > 0 and it % 1000 == 0:
                full = _path_cost(order, D)
                if abs(full - current_cost) > 1e-6 * (abs(full) + 1.0):
                    current_cost = full
                    if full < best_cost:
                        best_order = list(order)
                        best_cost = full
        return best_order

    n_slots = len(anchors) + 1
    slot_open = (list(slots) + [False] * n_slots)[:n_slots]
    open_slots = [i for i, v in enumerate(slot_open) if v]

    if not open_slots:
        return list(anchors)

    shuffled_free = list(free_ids)
    random.shuffle(shuffled_free)
    slot_contents = [[] for _ in range(n_slots)]
    for idx, fid in enumerate(shuffled_free):
        slot_contents[open_slots[idx % len(open_slots)]].append(fid)

    for si in open_slots:
        if random.random() < 0.5:
            start_anchor = (
                anchors[si - 1]
                if si > 0
                else (slot_contents[si][0] if slot_contents[si] else 0)
            )
            slot_contents[si] = _nearest_neighbor_init(
                slot_contents[si], start_anchor, D
            )
        else:
            random.shuffle(slot_contents[si])

    def build_order():
        result = []
        for si in range(n_slots):
            result.extend(slot_contents[si])
            if si < len(anchors):
                result.append(anchors[si])
        return result

    order = build_order()
    current_cost = _path_cost(order, D)
    best_slots = copy.deepcopy(slot_contents)
    best_cost = current_cost
    cooling = (T_end / T_start) ** (1.0 / max(iterations, 1))
    T = T_start

    # Pre-compute slot → global position ranges
    def _slot_global_range(si: int) -> tuple[int, int]:
        """Return (start, end_exclusive) global indices for slot *si*."""
        pos = 0
        for s in range(si):
            pos += len(slot_contents[s]) + (1 if s < len(anchors) else 0)
        return pos, pos + len(slot_contents[si])

    for it in range(iterations):
        if random.random() < 0.6 and open_slots:
            si = random.choice(open_slots)
            sl = slot_contents[si]
            if len(sl) < 2:
                T *= cooling
                continue
            i, j = sorted(random.sample(range(len(sl)), 2))
            # Compute delta using global-order reversal_delta
            g_start, _ = _slot_global_range(si)
            gi, gj = g_start + i, g_start + j
            delta = _reversal_delta(order, gi, gj, D)
            if delta < 0 or random.random() < math.exp(-delta / T):
                sl[i : j + 1] = sl[i : j + 1][::-1]
                order[gi : gj + 1] = order[gi : gj + 1][::-1]
                current_cost += delta
                if current_cost < best_cost:
                    best_slots = copy.deepcopy(slot_contents)
                    best_cost = current_cost
            # rejected: nothing changed
        elif len(open_slots) >= 2 and free_ids:
            si = random.choice(open_slots)
            sj = random.choice([s for s in open_slots if s != si])
            if not slot_contents[si]:
                T *= cooling
                continue
            idx = random.randrange(len(slot_contents[si]))
            tid = slot_contents[si][idx]
            ins = random.randrange(len(slot_contents[sj]) + 1)
            delta, new_order = _inter_slot_move_delta(
                si, idx, sj, ins, tid, order, D, slot_contents, anchors,
            )
            if delta < 0 or random.random() < math.exp(-delta / T):
                slot_contents[si].pop(idx)
                slot_contents[sj].insert(ins, tid)
                order = new_order
                current_cost += delta
                if current_cost < best_cost:
                    best_slots = copy.deepcopy(slot_contents)
                    best_cost = current_cost
            # rejected: nothing changed (delta was computed on copies)
        T *= cooling

        # Periodic full-cost recomputation to prevent float drift
        if it > 0 and it % 1000 == 0:
            full = _path_cost(build_order(), D)
            if abs(full - current_cost) > 1e-6 * (abs(full) + 1.0):
                order = build_order()
                current_cost = full
                if full < best_cost:
                    best_slots = copy.deepcopy(slot_contents)
                    best_cost = full

    slot_contents[:] = best_slots
    return build_order()


def _affected_delta(order, new_order, lo, hi, D):
    """Delta over the contiguous edge span that a local move can change."""
    lo = max(0, lo)
    hi = min(len(order) - 2, hi)
    if lo > hi:
        return 0.0
    old = sum(D[order[k], order[k + 1]] for k in range(lo, hi + 1))
    new = sum(D[new_order[k], new_order[k + 1]] for k in range(lo, hi + 1))
    return new - old


def _insertion_delta(order, src, dst, D):
    """Cost change of moving order[src] to final index dst."""
    new = list(order)
    item = new.pop(src)
    new.insert(dst, item)
    lo = min(src, dst) - 1
    hi = max(src, dst) + 1
    return _affected_delta(order, new, lo, hi, D)


def _swap_delta(order, i, j, D):
    """Cost change of swapping two positions in a directed path."""
    new = list(order)
    new[i], new[j] = new[j], new[i]
    return _affected_delta(order, new, min(i, j) - 1, max(i, j) + 1, D)


def _auto_temperatures(D):
    """Choose annealing temperatures from the actual score differences."""
    off = D[~np.eye(D.shape[0], dtype=bool)]
    scale = float(np.std(off)) if off.size else 0.0
    if scale < 1e-7:
        mean = float(np.mean(off)) if off.size else 0.0
        scale = max(mean * 0.05, 1e-4)
    t_start = max(scale / math.log(2.0), 1e-5)
    t_end = max(t_start * 1e-3, 1e-9)
    return t_start, t_end


def _solve_atsp_with_anchors(
    all_ids, anchors, slots, D, iterations=None, T_start=None, T_end=None,
    stagnation_limit=None,
):
    """Annealing over canonical slot contents with directed local moves.

    Anchors stay in their given order. Reversals, insertions and swaps operate
    within a slot; relocations may move a free track between open slots.
    """
    all_ids = list(all_ids)
    n = len(all_ids)
    if n <= 1:
        return all_ids

    anchors = list(anchors)
    free_ids = [x for x in all_ids if x not in set(anchors)]
    if iterations is None:
        iterations = max(n * 500, 5000)
    if stagnation_limit is None:
        stagnation_limit = max(500, n * 50)

    if not anchors:
        slots = [True]
    n_slots = len(anchors) + 1
    slot_open = (list(slots) + [False] * n_slots)[:n_slots]
    open_slots = [i for i, value in enumerate(slot_open) if value]
    if not open_slots:
        return [x for x in all_ids if x in set(anchors)]

    shuffled = list(free_ids)
    random.shuffle(shuffled)
    slot_contents = [[] for _ in range(n_slots)]
    if anchors:
        for idx, tid in enumerate(shuffled):
            slot_contents[open_slots[idx % len(open_slots)]].append(tid)
    else:
        slot_contents[open_slots[0]] = shuffled

    for si in open_slots:
        contents = slot_contents[si]
        if len(contents) < 2:
            continue
        if random.random() < 0.5:
            start = anchors[si - 1] if si > 0 else contents[0]
            slot_contents[si] = _nearest_neighbor_init(contents, start, D)
        else:
            random.shuffle(contents)

    def build_order():
        result = []
        for si in range(n_slots):
            result.extend(slot_contents[si])
            if si < len(anchors):
                result.append(anchors[si])
        return result

    order = build_order()
    current_cost = _path_cost(order, D)
    best_cost = current_cost
    best_slots = copy.deepcopy(slot_contents)

    auto_start, auto_end = _auto_temperatures(D)
    T = float(T_start) if T_start is not None else auto_start
    end_T = float(T_end) if T_end is not None else auto_end
    cooling = (end_T / T) ** (1.0 / max(iterations, 1))

    no_improve = 0
    for it in range(iterations):
        proposal = random.random()
        candidate = None
        new_order = None
        delta = 0.0

        if len(open_slots) >= 2 and proposal >= 0.85:
            si = random.choice(open_slots)
            if not slot_contents[si]:
                T *= cooling
                continue
            sj = random.choice([s for s in open_slots if s != si])
            idx = random.randrange(len(slot_contents[si]))
            tid = slot_contents[si][idx]
            ins = random.randrange(len(slot_contents[sj]) + 1)
            delta, new_order = _inter_slot_move_delta(
                si, idx, sj, ins, tid, order, D, slot_contents, anchors,
            )
            candidate = copy.deepcopy(slot_contents)
            candidate[si].pop(idx)
            candidate[sj].insert(ins, tid)
        else:
            movable = [s for s in open_slots if len(slot_contents[s]) >= 2]
            if not movable:
                T *= cooling
                continue
            si = random.choice(movable)
            sl = slot_contents[si]
            start = sum(len(slot_contents[k]) + (1 if k < len(anchors) else 0)
                        for k in range(si))
            candidate = copy.deepcopy(slot_contents)
            csl = candidate[si]

            if proposal < 0.35:
                i, j = sorted(random.sample(range(len(sl)), 2))
                delta = _reversal_delta(order, start + i, start + j, D)
                csl[i:j + 1] = csl[i:j + 1][::-1]
            elif proposal < 0.665:
                i, j = random.sample(range(len(sl)), 2)
                delta = _insertion_delta(order, start + i, start + j, D)
                item = csl.pop(i)
                csl.insert(j, item)
            else:
                i, j = random.sample(range(len(sl)), 2)
                delta = _swap_delta(order, start + i, start + j, D)
                csl[i], csl[j] = csl[j], csl[i]

            new_order = build_order_from(candidate, anchors)

        if delta < 0 or random.random() < math.exp(-min(delta / T, 700)):
            slot_contents = candidate
            order = new_order
            current_cost += delta
            if current_cost < best_cost:
                best_cost = current_cost
                best_slots = copy.deepcopy(slot_contents)
                no_improve = 0
            else:
                no_improve += 1
        else:
            no_improve += 1

        T *= cooling

        if it and it % 1000 == 0:
            full = _path_cost(order, D)
            if abs(full - current_cost) > 1e-6 * (abs(full) + 1.0):
                current_cost = full
                order = build_order()
                if full < best_cost:
                    best_cost = full
                    best_slots = copy.deepcopy(slot_contents)
                    no_improve = 0

        if no_improve >= stagnation_limit and T <= end_T * 10.0:
            break

    slot_contents[:] = best_slots
    return build_order()


def build_order_from(slot_contents, anchors):
    result = []
    for si, contents in enumerate(slot_contents):
        result.extend(contents)
        if si < len(anchors):
            result.append(anchors[si])
    return result


def _run_smart_sorting(db: dict, descs: list, pl_id: str, pl_name: str,
                       progress_cb=None, settings=None,
                       stats_cache=None, snapshot_id=None,
                       scoring_config=None):
    """
    Run SA sorting, return (ordered_descs, cost) tuple.
    Pure logic — no UI/no console.

    Parameters
    ----------
    db : dict
        Track database keyed by track_id.
    descs : list
        Track descriptor dicts (must have ``track_id``, ``name``, ``artist``).
    pl_id : str
        Spotify playlist ID.
    pl_name : str
        Playlist name (for logging only).
    progress_cb : callable(str) -> None, optional
        Synchronous progress callback.  Called from the worker thread; the
        caller is responsible for thread-safe delivery to the UI.
    settings : ``config.Settings``, optional
        If None, ``config.load_settings()`` is called to read SA parameters
        (iterations multiplier, n_runs, T_start, T_end).
    stats_cache : ``StatsResult`` | None, optional
        Pre-loaded per-playlist calibration stats.  If None, the solver
        refuses to run (raises RuntimeError) — sorting requires valid
        calibration data per the stats-analysis workflow.
    snapshot_id : str | None
        Used to re-save the cache with ``last_used_for_sort_at`` timestamp.
    """
    if settings is None:
        from playlist_arranger.config import load_settings
        settings = load_settings()

    def _log(msg: str) -> None:
        logger.info("%s", msg)
        if progress_cb:
            progress_cb(msg)

    global _LAST_SCORING_DIAGNOSTICS
    _LAST_SCORING_DIAGNOSTICS = None

    # ── Validate stats cache ──────────────────────────────────────────────
    if stats_cache is None:
        raise RuntimeError(
            f"No stats analysis available for playlist {pl_id[:12]} — "
            f"run 'Analyze Statistics' first before sorting."
        )
    if "flatness" not in stats_cache.components:
        raise RuntimeError(
            f"Stats cache for {pl_id[:12]} is missing flatness calibration — "
            f"re-run 'Analyze Statistics'."
        )

    # ── Apply cached calibration scales ───────────────────────────────────
    dyn_scale_val = stats_cache.components.get("dynamic_range")
    onset_scale_val = stats_cache.components.get("onset_str")
    flat_scale_val = stats_cache.components.get("flatness")
    transition_scale_val = stats_cache.components.get("transition")

    dyn_scale = float(dyn_scale_val.calibration_scale) if dyn_scale_val else 20.0
    onset_scale = float(onset_scale_val.calibration_scale) if onset_scale_val else 2.0
    flat_scale = float(flat_scale_val.calibration_scale) if flat_scale_val else 0.01
    transition_scale = float(transition_scale_val.calibration_scale) if transition_scale_val else 0.25

    _log(
        f"Using per-playlist calibration: dyn_scale={dyn_scale:.2f}, "
        f"onset_scale={onset_scale:.2f}, flat_scale={flat_scale:.4f}"
    )

    if scoring_config is None:
        scoring_config = ScoringConfig.from_settings(settings)
    _log(
        "Effective weights (similarity shares): "
        + ", ".join(f"{k}={v:.3f}" for k, v in scoring_config.resolved_weights().items())
    )

    try:
        plan = _load_anchors_file(pl_id)
        if not plan:
            plan = [{"type": "placeholder"}]

        n_anchors = sum(1 for e in plan if e["type"] == "anchor")
        if n_anchors == 0:
            _log(
                "No anchors in plan — running unconstrained free-TSP sort over "
                "all tracks (single open slot, no anchor pinning)."
            )
            plan = [{"type": "placeholder"}]
            # Deliberately NOT returning — fall through. The subsequent
            # index-array construction below naturally produces anchors_idx=[]
            # and slots=[True] for this plan, which _solve_atsp_with_anchors()
            # already handles via its `if not anchors:` free-TSP branch.

        # Build index arrays
        desc_by_id = {d["track_id"]: d for d in descs}
        track_ids = [d["track_id"] for d in descs]
        tid_to_idx = {tid: i for i, tid in enumerate(track_ids)}

        anchors_idx = [
            tid_to_idx[e["track_id"]] for e in plan if e["type"] == "anchor"
        ]
        slots = []
        ap = [j for j, e in enumerate(plan) if e["type"] == "anchor"]
        if ap:
            slots = [
                any(plan[k]["type"] == "placeholder" for k in range(0, ap[0]))
            ]
            for i in range(len(ap) - 1):
                slots.append(
                    any(
                        plan[k]["type"] == "placeholder"
                        for k in range(ap[i] + 1, ap[i + 1])
                    )
                )
            slots.append(
                any(
                    plan[k]["type"] == "placeholder"
                    for k in range(ap[-1] + 1, len(plan))
                )
            )

        # Load track data from DB + embeddings
        all_tracks = [db[tid] for tid in track_ids if tid in db]
        if len(all_tracks) != len(track_ids):
            _log("Some tracks not in DB — sorting may be degraded.")
            valid_ids = [
                t.get("track_id", tid)
                for tid, t in zip(track_ids, all_tracks)
            ]
            new_tid_to_idx = {tid: i for i, tid in enumerate(valid_ids)}
            filtered_anchors = []
            new_plan = []
            for e in plan:
                if (
                    e["type"] == "anchor"
                    and e["track_id"] in new_tid_to_idx
                ):
                    filtered_anchors.append(new_tid_to_idx[e["track_id"]])
                    new_plan.append(e)
                elif e["type"] == "placeholder":
                    new_plan.append(e)
            anchors_idx = filtered_anchors
            slots = []
            ap_new = [j for j, e in enumerate(new_plan) if e["type"] == "anchor"]
            if ap_new:
                slots = [
                    any(
                        new_plan[k]["type"] == "placeholder"
                        for k in range(0, ap_new[0])
                    )
                ]
                for i in range(len(ap_new) - 1):
                    slots.append(
                        any(
                            new_plan[k]["type"] == "placeholder"
                            for k in range(ap_new[i] + 1, ap_new[i + 1])
                        )
                    )
                slots.append(
                    any(
                        new_plan[k]["type"] == "placeholder"
                        for k in range(ap_new[-1] + 1, len(new_plan))
                    )
                )
            all_tracks = [db[tid] for tid in valid_ids]
            track_ids = valid_ids
            tid_to_idx = new_tid_to_idx

        embeddings = [_load_embedding(tid, db) for tid in track_ids]

        n_total = len(all_tracks)

        # ── Reuse weight-independent component scores ─────────────────────
        identity = scoring_input_identity(
            all_tracks, embeddings,
            dyn_scale=dyn_scale, onset_scale=onset_scale,
            flat_scale=flat_scale, transition_scale=transition_scale,
        )
        cached = _SORTING_CACHE.get(pl_id)
        if cached and cached.get("identity") == identity:
            model = ScoringModel(cached["components"], scoring_config)
            _log(f"Using cached component scores ({n_total}×{n_total})")
        else:
            _log(
                f"Building component scores for {n_total} tracks "
                f"({n_total*n_total} pairs)..."
            )
            model = build_scoring_model(
                all_tracks, embeddings, scoring_config,
                dyn_scale=dyn_scale, onset_scale=onset_scale,
                flat_scale=flat_scale, transition_scale=transition_scale,
            )
            _SORTING_CACHE[pl_id] = {
                "identity": identity,
                "components": model.components,
            }
        D = model.D
        _log(
            f"Calibration applied: dyn_scale={dyn_scale:.2f}, "
            f"onset_scale={onset_scale:.2f}, flat_scale={flat_scale:.4f}"
        )

        # ── Distance matrix diagnostics ───────────────────────────────────
        stats = _compute_distance_stats(D)
        _log(
            f"Distance matrix stats: min={stats['min']:.2f} max={stats['max']:.2f} "
            f"mean={stats['mean']:.2f} std={stats['std']:.2f} CV={stats['cv']:.2f} "
            f"(n={stats['n']})"
        )
        for name, info in model.diagnostics().items():
            _log(
                f"Component {name}: weight={info['weight']:.3f} "
                f"coverage={info['coverage']:.0%} spread={info['spread']:.3f} "
                f"clipped={info['clipped']:.0%}"
            )

        track_names = [
            all_tracks[i].get("name", "?") if i < len(all_tracks) else "?"
            for i in range(len(track_ids))
        ]
        csv_path = _dump_distance_csv(D, track_names, track_ids, pl_id)
        if csv_path:
            _log(f"Distance matrix dumped to {csv_path}")

        hist_path = _render_distance_histogram(D, pl_id)
        if hist_path:
            _update_last_histogram_path(hist_path)

        all_indices = list(range(len(all_tracks)))
        iters = max(n_total * settings.sa_iterations_multiplier, 5000)
        N_RUNS = settings.sa_n_runs

        _log(
            f"SA: up to {N_RUNS} runs × {iters} proposals, "
            "temperatures calibrated from current distances"
        )
        best_order, best_cost = None, float("inf")
        for run in range(N_RUNS):
            candidate = _solve_atsp_with_anchors(
                all_indices, anchors_idx, slots, D, iterations=iters,
            )
            cost = _path_cost(candidate, D)
            if cost < best_cost:
                best_cost, best_order = cost, candidate
            if (run + 1) % 20 == 0 or run == 0:
                _log(f"  Run {run+1}/{N_RUNS}  best={best_cost:.4f}")

        ordered = best_order
        _log(f"Best cost: {best_cost:.4f}")
        _LAST_SCORING_DIAGNOSTICS = model.diagnostics(ordered)
        for name, info in _LAST_SCORING_DIAGNOSTICS.items():
            _log(
                f"Route contribution {name}: {info['contribution']:.3f} "
                f"(share={info['weight']:.3f}, spread={info['spread']:.3f})"
            )

        # Build ordered list
        ordered_descs = []
        anchor_set = set(anchors_idx)
        for idx in ordered:
            tid = track_ids[idx]
            d = desc_by_id.get(
                tid, {"track_id": tid, "name": "?", "artist": "?"}
            )
            ordered_descs.append(d)

        # ── Re-save cache with sort timestamp for audit trail ─────────────
        if snapshot_id:
            try:
                import datetime as _dt
                from playlist_arranger.sorting.stats_analysis import save_stats_cache
                stats_cache.last_used_for_sort_at = _dt.datetime.now().isoformat()
                save_stats_cache(stats_cache)
                _log(f"Stats cache updated with sort timestamp for snapshot {snapshot_id[:12]}")
            except Exception:
                logger.exception("Failed to update stats cache sort timestamp")

        return ordered_descs, float(best_cost)
    finally:
        # Scoring no longer installs values in module globals, so there is
        # nothing to restore here. Kept as a structural guard for future
        # resource cleanup in this long-running sort routine.
        pass
