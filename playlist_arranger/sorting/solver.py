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
    """Legacy temperature heuristic kept for compatibility.

    The directed candidate-guided local search no longer relies on an
    exponential temperature schedule; it uses first-improvement descent plus
    iterated-local-search kicks.
    """
    off = D[~np.eye(D.shape[0], dtype=bool)]
    scale = float(np.std(off)) if off.size else 0.0
    if scale < 1e-7:
        mean = float(np.mean(off)) if off.size else 0.0
        scale = max(mean * 0.05, 1e-4)
    t_start = max(scale / math.log(2.0), 1e-5)
    t_end = max(t_start * 1e-3, 1e-9)
    return t_start, t_end


def _kicks_per_run_from_multiplier(multiplier) -> int:
    """Map ``Settings.sa_iterations_multiplier`` to ILS kicks per run.

    Explicit mapping: ``clamp(multiplier // 80, 3, 60)``.
    The default 500 -> 6 kicks per run; 2000 -> 25 kicks per run.
    """
    try:
        value = int(multiplier)
    except (TypeError, ValueError):
        value = 500
    return max(3, min(60, value // 80))


# ── Fast list-based route helpers (O(1) move deltas) ─────────────────────────

def _path_cost_fast(order, D):
    """Path cost using ``D[a][b]`` row indexing (Python lists or numpy)."""
    total = 0.0
    for k in range(len(order) - 1):
        total += D[order[k]][order[k + 1]]
    return total


def _relocate_delta_fast(order, i, length, dst, D):
    """O(1) delta for moving block ``order[i:i+length]`` to reduced index dst.

    ``dst`` follows ``pop(i)`` + ``insert(dst, block)`` semantics: it is an
    index in the list after removing the block (0..n-length).
    """
    n = len(order)
    if length <= 0 or i < 0 or i + length > n or dst == i:
        return 0.0
    reduced_len = n - length
    if dst < 0 or dst > reduced_len:
        return 0.0

    first = order[i]
    last = order[i + length - 1]
    prev_node = order[i - 1] if i > 0 else None
    next_node = order[i + length] if i + length < n else None

    delta = 0.0
    if prev_node is not None:
        delta -= D[prev_node][first]
    if next_node is not None:
        delta -= D[last][next_node]
    if prev_node is not None and next_node is not None:
        delta += D[prev_node][next_node]

    before = (order[dst - 1] if dst - 1 < i else order[dst - 1 + length]) \
        if dst > 0 else None
    after = (order[dst] if dst < i else order[dst + length]) \
        if dst < reduced_len else None

    if before is not None and after is not None:
        delta -= D[before][after]
    if before is not None:
        delta += D[before][first]
    if after is not None:
        delta += D[last][after]
    return delta


def _swap_delta_fast(order, i, j, D):
    """O(1) delta for swapping two positions in a directed path."""
    if i == j:
        return 0.0
    if i > j:
        i, j = j, i
    n = len(order)
    x, y = order[i], order[j]
    if j == i + 1:
        delta = D[y][x] - D[x][y]
        if i > 0:
            prev_node = order[i - 1]
            delta += D[prev_node][y] - D[prev_node][x]
        if j + 1 < n:
            next_node = order[j + 1]
            delta += D[x][next_node] - D[y][next_node]
        return delta

    prev_i = order[i - 1] if i > 0 else None
    next_i = order[i + 1]
    prev_j = order[j - 1]
    next_j = order[j + 1] if j + 1 < n else None

    delta = 0.0
    if prev_i is not None:
        delta += D[prev_i][y] - D[prev_i][x]
    delta += D[y][next_i] - D[x][next_i]
    delta += D[prev_j][x] - D[prev_j][y]
    if next_j is not None:
        delta += D[x][next_j] - D[y][next_j]
    return delta


def _apply_relocate_fast(order, i, length, dst):
    block = order[i:i + length]
    del order[i:i + length]
    order[dst:dst] = block


def _nearest_neighbor_order(free_ids, start, D):
    """Pure-Python nearest-neighbour path over *free_ids* starting at *start*.

    If *start* is one of *free_ids*, it is emitted first and excluded from the
    remaining candidates (avoids the self-pick the legacy helper made).
    """
    if not free_ids:
        return []
    remaining = list(free_ids)
    if start in remaining:
        remaining.remove(start)
        order = [start]
    else:
        order = []
    current = start
    while remaining:
        best_idx = 0
        best_val = D[current][remaining[0]]
        for idx in range(1, len(remaining)):
            val = D[current][remaining[idx]]
            if val < best_val:
                best_val = val
                best_idx = idx
        nxt = remaining.pop(best_idx)
        order.append(nxt)
        current = nxt
    return order


def _build_candidate_lists(all_ids, D, k):
    """Nearest-neighbour candidate targets for each track (directed-aware)."""
    cands = {}
    for x in all_ids:
        row = D[x]
        others = [y for y in all_ids if y != x]
        others.sort(key=lambda y: (row[y] if row[y] < D[y][x] else D[y][x], y))
        cands[x] = others[:k]
    return cands


def _relocate_allowed(order, i, length, dst, anchors_set,
                      anchor_positions, slot_open):
    """Check that inserting order[i:i+length] at reduced index dst stays in
    an open anchor slot.  Only anchors shift indices when the block moves."""
    if not anchors_set:
        return True
    count = 0
    for p in anchor_positions:
        if p < i:
            new_p = p
        elif p >= i + length:
            new_p = p - length
        else:
            return False  # block overlaps an anchor
        if new_p < dst:
            count += 1
    if count >= len(slot_open):
        return False
    return bool(slot_open[count])


def _candidate_descent(order, cost, D, cands, budget, anchors_set,
                       anchor_ids, slot_open):
    """First-improvement descent over candidate blocks (len 1-3) and swaps.

    Every delta evaluation consumes one unit of *budget*.  Returns
    ``(order, cost, used)``.
    """
    order = list(order)
    n = len(order)
    used = 0
    while used < budget:
        improved = False
        pos = [0] * n
        for idx, x in enumerate(order):
            pos[x] = idx
        anchor_pos = ([pos[a] for a in anchor_ids]
                      if anchors_set else [])

        for length in (1, 2, 3, 4, 5):
            if length > n:
                continue
            for i in range(n - length + 1):
                if used >= budget:
                    return order, cost, used
                block = order[i:i + length]
                if anchors_set and any(x in anchors_set for x in block):
                    continue
                targets = set()
                for x in block:
                    targets.update(cands[x])
                accepted = False
                for y in targets:
                    if used >= budget:
                        return order, cost, used
                    j = pos[y]
                    if i <= j < i + length:
                        continue
                    d1 = j if j < i else j - length
                    for dst in (d1, d1 + 1):
                        if dst == i or dst < 0 or dst > n - length:
                            continue
                        if anchors_set and not _relocate_allowed(
                            order, i, length, dst, anchors_set,
                            anchor_pos, slot_open,
                        ):
                            continue
                        used += 1
                        delta = _relocate_delta_fast(order, i, length, dst, D)
                        if delta < -1e-12:
                            _apply_relocate_fast(order, i, length, dst)
                            cost += delta
                            improved = True
                            accepted = True
                            for k, x in enumerate(order):
                                pos[x] = k
                            if anchors_set:
                                anchor_pos = [pos[a] for a in anchor_ids]
                            break
                    if accepted:
                        # Order/index layout changed; rescan from the next
                        # outer position using a fresh block.
                        break

        # Swaps between free tracks (anchors never move).
        for i in range(n):
            if used >= budget:
                return order, cost, used
            x = order[i]
            if anchors_set and x in anchors_set:
                continue
            for y in cands[x]:
                if anchors_set and y in anchors_set:
                    continue
                j = pos[y]
                if j <= i:
                    continue
                if used >= budget:
                    return order, cost, used
                used += 1
                delta = _swap_delta_fast(order, i, j, D)
                if delta < -1e-12:
                    order[i], order[j] = order[j], order[i]
                    cost += delta
                    improved = True
                    pos[x], pos[y] = j, i

        if not improved:
            break
    return order, cost, used


def _perturb_order(order, rng, anchors_set, slot_open):
    """Apply a few random legal kicks to escape a local optimum."""
    n = len(order)
    if n < 2:
        return list(order)
    p = list(order)
    max_kicks = max(2, min(5, n - 1))
    kicks = rng.randint(1, max_kicks)

    for _ in range(kicks):
        if not anchors_set:
            if rng.random() < 0.6:
                length = rng.choice((1, 1, 2, 3))
                if length >= n:
                    length = 1
                i = rng.randrange(n - length + 1)
                dst = rng.randrange(n - length + 1)
                if dst != i:
                    _apply_relocate_fast(p, i, length, dst)
            else:
                a, b = rng.sample(range(n), 2)
                p[a], p[b] = p[b], p[a]
            continue

        free_positions = [i for i, x in enumerate(p) if x not in anchors_set]
        if not free_positions:
            break
        if len(free_positions) >= 2 and rng.random() < 0.5:
            a, b = rng.sample(free_positions, 2)
            p[a], p[b] = p[b], p[a]
            continue

        length = rng.choice((1, 1, 2, 3))
        length = min(length, len(free_positions))
        starts = [
            i for i in range(n - length + 1)
            if all(p[i + k] not in anchors_set for k in range(length))
        ]
        if not starts:
            continue
        i = rng.choice(starts)
        anchor_positions = [idx for idx, x in enumerate(p) if x in anchors_set]
        red_len = n - length
        legal = [
            dst for dst in range(red_len + 1)
            if dst != i and _relocate_allowed(
                p, i, length, dst, anchors_set,
                anchor_positions, slot_open,
            )
        ]
        if legal:
            _apply_relocate_fast(p, i, length, rng.choice(legal))
    return p


def _solve_atsp_with_anchors(
    all_ids, anchors, slots, D, iterations=None, T_start=None, T_end=None,
    stagnation_limit=None, on_improvement=None, kicks=None,
    distance_list=None, candidates=None,
):
    """Directed ATSP path solver with anchor/slot constraints.

    Uses nearest-neighbour construction followed by candidate-guided
    first-improvement local search (block relocations of length 1-5 and
    swaps) with iterated-local-search kicks.  ``kicks`` (or ``iterations``,
    mapped via ``n_iters // (n * 80)``) controls the number of ILS kicks;
    the first descent always runs to convergence.  ``T_start``/``T_end`` and
    ``stagnation_limit`` are accepted for backward compatibility and are no
    longer used by the search.

    ``distance_list`` and ``candidates`` may be supplied by callers that
    reuse the same distance matrix across runs (avoids rebuilding per run).

    ``on_improvement(kick, total_kicks, best_cost)`` is invoked whenever an
    ILS kick beats the best cost so far.

    Raises ``ValueError`` if the anchor plan has no open slots (no
    placeholders) while free tracks remain — they would otherwise be
    silently dropped.
    """
    all_ids = list(all_ids)
    n = len(all_ids)
    if n <= 1:
        return all_ids

    anchors = list(anchors)
    anchor_set = set(anchors)
    free_ids = [x for x in all_ids if x not in anchor_set]
    if iterations is None:
        iterations = max(n * 500, 5000)

    if not anchors:
        slots = [True]
    n_slots = len(anchors) + 1
    slot_open = (list(slots) + [False] * n_slots)[:n_slots]
    open_slots = [i for i, value in enumerate(slot_open) if value]
    if not open_slots:
        if free_ids:
            raise ValueError(
                "Anchor plan has no placeholders — "
                f"{len(free_ids)} free track(s) have nowhere to go. "
                "Add a placeholder to the plan or clear anchors before sorting."
            )
        return list(anchors)

    # Fast row-indexable copy of the distance matrix.
    if distance_list is not None:
        Dl = distance_list
    else:
        Dl = D.tolist() if hasattr(D, "tolist") else D

    # ── Initialization: NN inside each open slot / full free route ───────
    if not anchors:
        start = random.choice(free_ids) if free_ids else all_ids[0]
        order = _nearest_neighbor_order(free_ids, start, Dl)
    else:
        shuffled = list(free_ids)
        random.shuffle(shuffled)
        slot_contents = [[] for _ in range(n_slots)]
        for idx, tid in enumerate(shuffled):
            slot_contents[open_slots[idx % len(open_slots)]].append(tid)
        for si in open_slots:
            contents = slot_contents[si]
            if len(contents) < 2:
                continue
            start = anchors[si - 1] if si > 0 else contents[0]
            slot_contents[si] = _nearest_neighbor_order(contents, start, Dl)
        order = []
        for si in range(n_slots):
            order.extend(slot_contents[si])
            if si < len(anchors):
                order.append(anchors[si])

    cost = _path_cost_fast(order, Dl)
    best_order = list(order)
    best_cost = cost

    if candidates is None:
        k = min(16, max(1, n - 1))
        cands = _build_candidate_lists(all_ids, Dl, k)
    else:
        cands = candidates
    anchor_ids = list(anchors)

    # First descent always runs to a local optimum (never cut off mid-sweep).
    order, cost, _ = _candidate_descent(
        order, cost, Dl, cands, 10 ** 9, anchor_set,
        anchor_ids, slot_open,
    )
    if cost < best_cost - 1e-12:
        best_order, best_cost = order, cost

    if kicks is not None:
        total_kicks = max(1, int(kicks))
    else:
        # ``iterations`` (old proposal count, default n*500) maps to a modest
        # number of ILS kicks.  Each kick is a full perturbation + descent.
        n_iters = max(1, int(iterations))
        total_kicks = max(3, min(60, n_iters // max(1, n * 80)))

    for kick in range(1, total_kicks + 1):
        if n <= 12 and not anchors and random.random() < 0.5:
            candidate_order = list(all_ids)
            random.shuffle(candidate_order)
        else:
            candidate_order = _perturb_order(
                best_order, random, anchor_set, slot_open,
            )
        candidate_cost = _path_cost_fast(candidate_order, Dl)
        new_order, new_cost, _ = _candidate_descent(
            candidate_order, candidate_cost, Dl, cands,
            10 ** 9, anchor_set, anchor_ids, slot_open,
        )
        if new_cost < best_cost - 1e-12:
            best_order, best_cost = new_order, new_cost
            if on_improvement is not None:
                on_improvement(kick, total_kicks, best_cost)

    return best_order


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
        If None, ``config.load_settings()`` is called to read solver
        parameters (kicks multiplier mapping to ``kicks_per_run``, n_runs).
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
        logger.debug("%s", msg)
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

        if anchors_idx and not any(slots) and len(track_ids) > len(anchors_idx):
            raise RuntimeError(
                "Anchor plan has no placeholders — free tracks have nowhere "
                "to go. Add a placeholder to the plan or clear anchors before "
                "sorting."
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
                f"Building distance matrix component scores for {n_total} "
                f"tracks ({n_total*n_total} pairs)..."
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
        N_RUNS = settings.sa_n_runs
        kicks_per_run = _kicks_per_run_from_multiplier(
            settings.sa_iterations_multiplier
        )
        # These depend only on the distance matrix / track list, not on the
        # run — build once and reuse across all runs.
        Dl_shared = D.tolist() if hasattr(D, "tolist") else D
        candidate_limit = min(16, max(1, len(all_indices) - 1))
        cands_shared = _build_candidate_lists(
            all_indices, Dl_shared, candidate_limit
        )

        _log(
            f"SA: {N_RUNS} runs × {kicks_per_run} kicks per run, "
            "candidate-guided local search"
        )
        best_order, best_cost = None, float("inf")
        for run in range(N_RUNS):
            def _on_improvement(kick, total_kicks, cost, _run=run, _best=best_cost):
                if cost < _best - 1e-12:
                    _log(
                        f"  Run {_run+1}/{N_RUNS} ILS kick {kick}/{total_kicks} "
                        f"best={cost:.4f}"
                    )

            candidate = _solve_atsp_with_anchors(
                all_indices, anchors_idx, slots, D, kicks=kicks_per_run,
                on_improvement=_on_improvement,
                distance_list=Dl_shared, candidates=cands_shared,
            )
            cost = _path_cost(candidate, D)
            if cost < best_cost - 1e-12:
                best_cost, best_order = cost, candidate
            _log(f"  Run {run+1}/{N_RUNS}  best={best_cost:.4f}")

        ordered = best_order
        _log(f"Best cost: {best_cost:.4f}")
        logger.info("Sort finished: %d tracks, best cost %.4f", n_total, best_cost)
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
