"""Track distance computation for smart sorting."""

import csv
import hashlib
import logging
import math
import pathlib
from dataclasses import dataclass, field

import numpy as np

import playlist_arranger.config as _cfg

# Weights dict is mutable — updates from settings propagate through the reference.
WEIGHTS = _cfg.WEIGHTS
CAMELOT_TO_IDX = _cfg.CAMELOT_TO_IDX
HOME_DIR = _cfg.HOME_DIR

# ARTIST_PENALTY and ALBUM_PENALTY are read via _cfg in _track_distance()
# to always pick up the latest value after settings save updates.

logger = logging.getLogger(__name__)


def _norm_text(s: str) -> str:
    return " ".join(str(s or "").strip().lower().split())


def _artist_tokens(s: str) -> set:
    txt = str(s or "").lower().replace("&", ",").replace(";", ",")
    return {p.strip() for p in txt.split(",") if p.strip()}


def _cos_dist(a: "np.ndarray", b: "np.ndarray") -> float:
    n = np.linalg.norm(a) * np.linalg.norm(b)
    if n < 1e-9:
        return 1.0
    return float(1.0 - np.dot(a, b) / n)


def _camelot_distance(cam_a: str, cam_b: str) -> float:
    if cam_a == "?" or cam_b == "?":
        return 0.5
    ia = CAMELOT_TO_IDX.get(cam_a, -1)
    ib = CAMELOT_TO_IDX.get(cam_b, -1)
    if ia < 0 or ib < 0:
        return 0.5
    ring_a, num_a = ia // 12, ia % 12
    ring_b, num_b = ib // 12, ib % 12
    circ = min(abs(num_a - num_b), 12 - abs(num_a - num_b))
    ring_penalty = 0 if ring_a == ring_b else 1
    return min(circ + ring_penalty, 6) / 6.0


def _robust_range(values, lo_pct=5, hi_pct=95, floor=1e-6) -> float:
    """Compute the p5-to-p95 range of a list of floats, clamped to `floor`.

    Robust to outliers — extreme values beyond the 5th/95th percentile do not
    inflate the normalization scale, which keeps distance values meaningful
    when a playlist contains just one extreme track.
    """
    if len(values) < 2:
        return floor
    lo, hi = np.percentile(values, [lo_pct, hi_pct])
    return max(hi - lo, floor)


def _calibrate_texture_scales(all_tracks: list) -> tuple[float, float]:
    """Compute per-playlist normalization scales for dynamic_range and onset_str.

    Returns (dyn_range_scale, onset_range_scale).  Each scale is the robust
    p5–p95 range across all tracks in the playlist.  Falls back to the
    empirically-chosen defaults (20.0, 2.0) when too few data points exist.

    Reads the same feature dicts that ``_track_distance`` uses:
    ``features``, ``start_seg``, ``end_seg``.
    """
    dyn_vals = []
    onset_vals = []

    for t in all_tracks:
        for section in ("features", "start_seg", "end_seg"):
            sec = t.get(section) or {}
            if "dynamic_range" in sec:
                dyn_vals.append(float(sec["dynamic_range"]))
            if "onset_str" in sec:
                onset_vals.append(float(sec["onset_str"]))

    dyn_scale = _robust_range(dyn_vals) if len(dyn_vals) >= 2 else 20.0
    onset_scale = _robust_range(onset_vals) if len(onset_vals) >= 2 else 2.0

    # Floor to avoid division by near-zero (e.g. all tracks identical)
    dyn_scale = max(dyn_scale, 0.5)
    onset_scale = max(onset_scale, 0.1)

    return dyn_scale, onset_scale


def _track_distance(ta: dict, tb: dict, emb_a, emb_b,
                    texture_scales=None, flat_scale=0.01,
                    transition_scale=0.25) -> float:
    """Compute distance between two tracks using all available features.

    Parameters
    ----------
    texture_scales : tuple[float, float] | None
        (dyn_range_scale, onset_range_scale) — per-playlist calibrated
        normalization divisors.  If None, defaults to (20.0, 2.0).
    flat_scale : float
        Per-playlist flatness calibration divisor.  Defaults to 0.01.
    transition_scale : float
        Per-playlist MFCC cosine distance calibration divisor.  Defaults to 0.25.
    """
    if texture_scales is None:
        dyn_scale, onset_scale = 20.0, 2.0
    else:
        dyn_scale, onset_scale = texture_scales

    fa = ta.get("features") or {}
    fb = tb.get("features") or {}
    end_a = ta.get("end_seg", fa)
    start_b = tb.get("start_seg", fb)

    if emb_a is not None and emb_b is not None:
        d_mood = min(_cos_dist(emb_a, emb_b) / 2.0, 1.0)
    else:
        ca = fa.get("chroma_cens") or fa.get("chroma_vals")
        cb = fb.get("chroma_cens") or fb.get("chroma_vals")
        if ca and cb:
            n = min(len(ca), len(cb))
            d_mood = min(
                _cos_dist(
                    np.array(ca[:n], dtype=np.float32),
                    np.array(cb[:n], dtype=np.float32),
                )
                / 2.0,
                1.0,
            )
        else:
            d_mood = 0.5

    bpm_end_a = end_a.get("bpm", fa.get("bpm", 120))
    bpm_start_b = start_b.get("bpm", fb.get("bpm", 120))
    d_bpm = min(abs(bpm_end_a - bpm_start_b) / 200.0, 1.0)

    mfcc_ea = (
        end_a.get("mfcc20")
        or end_a.get("mfcc13")
        or fa.get("mfcc20")
        or fa.get("mfcc13")
    )
    mfcc_sb = (
        start_b.get("mfcc20")
        or start_b.get("mfcc13")
        or fb.get("mfcc20")
        or fb.get("mfcc13")
    )
    if mfcc_ea and mfcc_sb:
        va = np.array(mfcc_ea, dtype=np.float32)
        vb = np.array(mfcc_sb, dtype=np.float32)
        n = min(len(va), len(vb))
        d_transition = min(_cos_dist(va[:n], vb[:n]) / transition_scale, 1.0)
    else:
        d_transition = 0.5

    cam_a = end_a.get("camelot", fa.get("camelot", "?"))
    cam_b = start_b.get("camelot", fb.get("camelot", "?"))
    d_key = _camelot_distance(cam_a, cam_b)

    rms_ea = end_a.get("rms_db", fa.get("rms_db", -20))
    rms_sb = start_b.get("rms_db", fb.get("rms_db", -20))
    d_energy = min(abs(rms_ea - rms_sb) / 60.0, 1.0)

    # ─── Texture distance (harm_ratio, flatness, dynamic_range, onset_str) ────
    # All four use end_seg_a vs start_seg_b (splice pattern).
    # Each sub-component normalized to [0,1], then equally weighted (0.25 each).

    # harmonic ratio: [0,1] naturally, abs diff is already in [0,1]
    harm_a = float(end_a.get("harm_ratio", fa.get("harm_ratio", 0.5)))
    harm_b = float(start_b.get("harm_ratio", fb.get("harm_ratio", 0.5)))
    d_harm = min(abs(harm_a - harm_b), 1.0)

    # spectral flatness: [0,1] naturally
    flat_a = float(end_a.get("flatness", fa.get("flatness", 0.5)))
    flat_b = float(start_b.get("flatness", fb.get("flatness", 0.5)))
    d_flat = min(abs(flat_a - flat_b) / flat_scale, 1.0)

    # dynamic range (dB): normalize by per-playlist robust p5-p95 range.
    # If not calibrated, dyn_scale defaults to 20.0 (empirical estimate).
    # Using a per-playlist range means a 2 dB difference is treated as more
    # significant in a playlist where the total spread is only 4 dB vs one
    # spanning 30 dB — matching how humans perceive contrast.
    dyn_a = float(end_a.get("dynamic_range", fa.get("dynamic_range", 10.0)))
    dyn_b = float(start_b.get("dynamic_range", fb.get("dynamic_range", 10.0)))
    d_dyn = min(abs(dyn_a - dyn_b) / dyn_scale, 1.0)

    # onset strength: normalize by per-playlist robust p5-p95 range.
    # If not calibrated, onset_scale defaults to 2.0 (empirical estimate).
    onset_a = float(end_a.get("onset_str", fa.get("onset_str", 1.0)))
    onset_b = float(start_b.get("onset_str", fb.get("onset_str", 1.0)))
    d_onset = min(abs(onset_a - onset_b) / onset_scale, 1.0)

    d_texture = 0.25 * d_harm + 0.25 * d_flat + 0.25 * d_dyn + 0.25 * d_onset

    # ─── Frequency balance (bass, mid, high vector distance) ──────────────────
    bass_a = float(end_a.get("bass", fa.get("bass", 0.33)))
    mid_a = float(end_a.get("mid", fa.get("mid", 0.33)))
    high_a = float(end_a.get("high", fa.get("high", 0.33)))
    bass_b = float(start_b.get("bass", fb.get("bass", 0.33)))
    mid_b = float(start_b.get("mid", fb.get("mid", 0.33)))
    high_b = float(start_b.get("high", fb.get("high", 0.33)))

    # Normalize each vector to unit sum.  If a vector sums to (near) zero
    # (silence / missing data), treat it as neutral 0.33/0.33/0.33 so the
    # distance computation doesn't compare an unnormalized (0,0,0) against a
    # normalized unit vector, which would produce a misleading result.
    sum_a = bass_a + mid_a + high_a
    sum_b = bass_b + mid_b + high_b
    if sum_a > 1e-9:
        bass_a /= sum_a
        mid_a /= sum_a
        high_a /= sum_a
    else:
        bass_a = mid_a = high_a = 1.0 / 3.0
    if sum_b > 1e-9:
        bass_b /= sum_b
        mid_b /= sum_b
        high_b /= sum_b
    else:
        bass_b = mid_b = high_b = 1.0 / 3.0

    d_freq = np.sqrt((bass_a - bass_b) ** 2 + (mid_a - mid_b) ** 2 + (high_a - high_b) ** 2)
    d_freq_balance = min(d_freq / np.sqrt(2.0), 1.0)  # normalize to [0,1]

    base = (
        WEIGHTS["mood"] * d_mood
        + WEIGHTS["bpm"] * d_bpm
        + WEIGHTS["transition"] * d_transition
        + WEIGHTS["key"] * d_key
        + WEIGHTS["energy"] * d_energy
        + WEIGHTS["texture"] * d_texture
        + WEIGHTS["freq_balance"] * d_freq_balance
    )

    artist_a = _artist_tokens(ta.get("artist", ""))
    artist_b = _artist_tokens(tb.get("artist", ""))
    album_a = _norm_text(ta.get("album", ""))
    album_b = _norm_text(tb.get("album", ""))
    if album_a and album_b and album_a == album_b:
        base += _cfg.ALBUM_PENALTY
    elif artist_a and artist_b and (artist_a & artist_b):
        base += _cfg.ARTIST_PENALTY

    # ─── Duration mismatch penalty ───────────────────────────────────────
    # Large relative duration mismatches (e.g. 90s interlude → 360s epic)
    # create jarring transitions.  Only apply the penalty when both
    # durations are known and differ beyond the configured tolerance.
    dur_a_ms = ta.get("duration_ms", 0)
    dur_b_ms = tb.get("duration_ms", 0)
    if dur_a_ms > 0 and dur_b_ms > 0:
        rel_diff = abs(dur_a_ms - dur_b_ms) / max(dur_a_ms, dur_b_ms)
        if rel_diff > _cfg.DURATION_TOLERANCE:
            dur_penalty = min(rel_diff * 0.5, 1.0) * 0.10
            base += dur_penalty

    return min(base, 1.0 + _cfg.ALBUM_PENALTY)


WEIGHT_NAMES = (
    "mood", "bpm", "transition", "key", "energy", "texture", "freq_balance"
)
SCORING_MODEL_VERSION = 2


def normalize_weights(weights) -> dict[str, float]:
    """Return non-negative component shares summing to one.

    Missing components are disabled. All-zero weights are valid and mean that
    similarity contributes nothing (only explicit penalties remain).
    """
    values = {name: float((weights or {}).get(name, 0.0)) for name in WEIGHT_NAMES}
    for name, value in values.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"weight {name!r} must be a finite non-negative number")
    total = sum(values.values())
    if total <= 0:
        return {name: 0.0 for name in WEIGHT_NAMES}
    return {name: value / total for name, value in values.items()}


@dataclass(frozen=True)
class ScoringConfig:
    """The complete, explicit configuration for turning features into scores."""

    weights: dict = field(default_factory=lambda: dict(WEIGHTS))
    artist_penalty: float = 0.18
    album_penalty: float = 0.30
    duration_tolerance: float = 0.10

    def __post_init__(self):
        # Validate eagerly; sorting must never install bad values globally.
        normalize_weights(self.weights)

    @classmethod
    def from_settings(cls, settings):
        weights = {
            name: getattr(settings, f"w_{name}")
            for name in WEIGHT_NAMES
        }
        return cls(
            weights=weights,
            artist_penalty=float(settings.artist_penalty),
            album_penalty=float(settings.album_penalty),
            duration_tolerance=float(settings.duration_tolerance),
        )

    def resolved_weights(self) -> dict[str, float]:
        return normalize_weights(self.weights)


@dataclass
class ScoringComponents:
    """Weight-independent pair scores, reusable across weight changes."""

    n: int
    matrices: dict[str, np.ndarray]
    coverage: dict[str, np.ndarray]
    artist_same: np.ndarray
    album_same: np.ndarray
    duration_diff: np.ndarray
    identity: str = ""


class ScoringModel:
    """A scoring configuration applied to one fixed set of components."""

    version = SCORING_MODEL_VERSION

    def __init__(self, components: ScoringComponents, config: ScoringConfig):
        self.components = components
        self.config = config
        self.weights = config.resolved_weights()
        n = components.n

        sim = np.zeros((n, n), dtype=np.float64)
        for name in WEIGHT_NAMES:
            share = self.weights[name]
            if share:
                sim += share * components.matrices[name]

        penalties = np.zeros((n, n), dtype=np.float64)
        album = components.album_same.astype(bool)
        artist = components.artist_same.astype(bool) & ~album
        penalties += album * float(config.album_penalty)
        penalties += artist * float(config.artist_penalty)

        over = components.duration_diff > float(config.duration_tolerance)
        duration_penalty = np.minimum(components.duration_diff * 0.5, 1.0) * 0.10
        penalties += over * duration_penalty

        self.D = (sim + penalties).astype(np.float32)
        np.fill_diagonal(self.D, 0.0)

    def diagnostics(self, order=None) -> dict[str, dict]:
        """Describe how much each component can and does affect the result."""
        result = {}
        n = self.components.n
        edge_pairs = []
        if order is not None:
            edge_pairs = [(order[i], order[i + 1]) for i in range(len(order) - 1)]

        for name in WEIGHT_NAMES:
            values = self.components.matrices[name]
            coverage = self.components.coverage[name].astype(bool)
            off_diag = ~np.eye(n, dtype=bool)
            usable = off_diag & coverage
            usable_values = values[usable]
            spread = float(np.std(usable_values)) if usable_values.size else 0.0
            clipped = (
                float(np.mean(usable_values >= 0.999)) if usable_values.size else 0.0
            )
            contribution = 0.0
            if edge_pairs:
                contribution = float(self.weights[name] * sum(
                    values[a, b] for a, b in edge_pairs
                ))
            result[name] = {
                "weight": self.weights[name],
                "coverage": (
                    float(np.mean(coverage[off_diag]))
                    if off_diag.any() else 0.0
                ),
                "spread": spread,
                "clipped": clipped,
                "contribution": contribution,
            }
        return result


def _endpoint_value(end, full, key, default):
    if key in end and end[key] is not None:
        return end[key], True
    if key in full and full[key] is not None:
        return full[key], True
    return default, False


def _pair_components(ta, tb, emb_a, emb_b, dyn_scale, onset_scale,
                     flat_scale, transition_scale):
    """Compute normalized pair scores plus whether each used real data."""
    fa = ta.get("features") or {}
    fb = tb.get("features") or {}
    end_a = ta.get("end_seg") or fa
    start_b = tb.get("start_seg") or fb
    values, available = {}, {}

    if emb_a is not None and emb_b is not None:
        values["mood"] = min(_cos_dist(emb_a, emb_b) / 2.0, 1.0)
        available["mood"] = True
    else:
        ca = fa.get("chroma_cens") or fa.get("chroma_vals")
        cb = fb.get("chroma_cens") or fb.get("chroma_vals")
        if ca and cb:
            n = min(len(ca), len(cb))
            values["mood"] = min(_cos_dist(
                np.array(ca[:n], dtype=np.float32),
                np.array(cb[:n], dtype=np.float32),
            ) / 2.0, 1.0)
            available["mood"] = True
        else:
            values["mood"] = 0.5
            available["mood"] = False

    bpm_a, has_a = _endpoint_value(end_a, fa, "bpm", 120)
    bpm_b, has_b = _endpoint_value(start_b, fb, "bpm", 120)
    values["bpm"] = min(abs(bpm_a - bpm_b) / 200.0, 1.0)
    available["bpm"] = has_a and has_b

    mfcc_a = (end_a.get("mfcc20") or end_a.get("mfcc13")
              or fa.get("mfcc20") or fa.get("mfcc13"))
    mfcc_b = (start_b.get("mfcc20") or start_b.get("mfcc13")
              or fb.get("mfcc20") or fb.get("mfcc13"))
    if mfcc_a and mfcc_b:
        va = np.array(mfcc_a, dtype=np.float32)
        vb = np.array(mfcc_b, dtype=np.float32)
        n = min(len(va), len(vb))
        values["transition"] = min(_cos_dist(va[:n], vb[:n]) / transition_scale, 1.0)
        available["transition"] = True
    else:
        values["transition"] = 0.5
        available["transition"] = False

    cam_a, has_a = _endpoint_value(end_a, fa, "camelot", "?")
    cam_b, has_b = _endpoint_value(start_b, fb, "camelot", "?")
    values["key"] = _camelot_distance(cam_a, cam_b)
    available["key"] = has_a and has_b and cam_a != "?" and cam_b != "?"

    rms_a, has_a = _endpoint_value(end_a, fa, "rms_db", -20)
    rms_b, has_b = _endpoint_value(start_b, fb, "rms_db", -20)
    values["energy"] = min(abs(rms_a - rms_b) / 60.0, 1.0)
    available["energy"] = has_a and has_b

    harm_a, ha = _endpoint_value(end_a, fa, "harm_ratio", 0.5)
    harm_b, hb = _endpoint_value(start_b, fb, "harm_ratio", 0.5)
    flat_a, fla = _endpoint_value(end_a, fa, "flatness", 0.5)
    flat_b, flb = _endpoint_value(start_b, fb, "flatness", 0.5)
    dyn_a, da = _endpoint_value(end_a, fa, "dynamic_range", 10.0)
    dyn_b, db = _endpoint_value(start_b, fb, "dynamic_range", 10.0)
    onset_a, oa = _endpoint_value(end_a, fa, "onset_str", 1.0)
    onset_b, ob = _endpoint_value(start_b, fb, "onset_str", 1.0)
    values["texture"] = 0.25 * min(abs(harm_a - harm_b), 1.0) \
        + 0.25 * min(abs(flat_a - flat_b) / flat_scale, 1.0) \
        + 0.25 * min(abs(dyn_a - dyn_b) / dyn_scale, 1.0) \
        + 0.25 * min(abs(onset_a - onset_b) / onset_scale, 1.0)
    available["texture"] = any(
        a and b for a, b in ((ha, hb), (fla, flb), (da, db), (oa, ob))
    )

    channels_a, ca = [], True
    channels_b, cb = [], True
    for key in ("bass", "mid", "high"):
        av, a_ok = _endpoint_value(end_a, fa, key, 1.0 / 3.0)
        bv, b_ok = _endpoint_value(start_b, fb, key, 1.0 / 3.0)
        channels_a.append(float(av))
        channels_b.append(float(bv))
        ca = ca and a_ok
        cb = cb and b_ok
    sum_a, sum_b = sum(channels_a), sum(channels_b)
    if sum_a > 1e-9:
        channels_a = [v / sum_a for v in channels_a]
    else:
        channels_a = [1.0 / 3.0] * 3
    if sum_b > 1e-9:
        channels_b = [v / sum_b for v in channels_b]
    else:
        channels_b = [1.0 / 3.0] * 3
    values["freq_balance"] = min(math.sqrt(sum(
        (a - b) ** 2 for a, b in zip(channels_a, channels_b)
    )) / math.sqrt(2.0), 1.0)
    available["freq_balance"] = ca and cb
    return values, available


def build_scoring_model(all_tracks, embeddings, config: ScoringConfig, *,
                        dyn_scale=20.0, onset_scale=2.0, flat_scale=0.01,
                        transition_scale=0.25) -> ScoringModel:
    """Build reusable component matrices and apply *config* to them."""
    n = len(all_tracks)
    matrices = {name: np.zeros((n, n), dtype=np.float32) for name in WEIGHT_NAMES}
    coverage = {name: np.zeros((n, n), dtype=bool) for name in WEIGHT_NAMES}
    artist_same = np.zeros((n, n), dtype=bool)
    album_same = np.zeros((n, n), dtype=bool)
    duration_diff = np.zeros((n, n), dtype=np.float32)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            values, available = _pair_components(
                all_tracks[i], all_tracks[j], embeddings[i], embeddings[j],
                dyn_scale, onset_scale, flat_scale, transition_scale,
            )
            for name in WEIGHT_NAMES:
                matrices[name][i, j] = values[name]
                coverage[name][i, j] = available[name]

            aa = _artist_tokens(all_tracks[i].get("artist", ""))
            ab = _artist_tokens(all_tracks[j].get("artist", ""))
            album_a = _norm_text(all_tracks[i].get("album", ""))
            album_b = _norm_text(all_tracks[j].get("album", ""))
            artist_same[i, j] = bool(aa and ab and aa & ab)
            album_same[i, j] = bool(album_a and album_a == album_b)
            da = all_tracks[i].get("duration_ms", 0) or 0
            db = all_tracks[j].get("duration_ms", 0) or 0
            if da > 0 and db > 0:
                duration_diff[i, j] = abs(da - db) / max(da, db)

    components = ScoringComponents(
        n=n, matrices=matrices, coverage=coverage,
        artist_same=artist_same, album_same=album_same,
        duration_diff=duration_diff,
    )
    return ScoringModel(components, config)


def scoring_input_identity(all_tracks, embeddings, *, dyn_scale, onset_scale,
                           flat_scale, transition_scale) -> str:
    """Fingerprint everything that can change the weight-independent scores."""
    digest = hashlib.sha256()
    digest.update(repr((
        SCORING_MODEL_VERSION, float(dyn_scale), float(onset_scale),
        float(flat_scale), float(transition_scale),
    )).encode())
    for track in all_tracks:
        for key in (
            "track_id", "features", "start_seg", "end_seg",
            "artist", "album", "duration_ms",
        ):
            digest.update(repr(track.get(key)).encode())
        digest.update(b"\0")
    for embedding in embeddings:
        if embedding is None:
            digest.update(b"none\0")
        else:
            arr = np.ascontiguousarray(embedding)
            digest.update(str((arr.dtype.str, arr.shape)).encode())
            digest.update(arr.tobytes())
    return digest.hexdigest()


def _track_distance(ta: dict, tb: dict, emb_a, emb_b,
                    texture_scales=None, flat_scale=0.01,
                    transition_scale=0.25, config=None) -> float:
    """Compatibility wrapper for one pair with an explicit config.

    Sort paths pass *config* directly. Without one, current module settings
    are resolved once for this call.
    """
    if config is None:
        config = ScoringConfig(
            weights=dict(_cfg.WEIGHTS),
            artist_penalty=_cfg.ARTIST_PENALTY,
            album_penalty=_cfg.ALBUM_PENALTY,
            duration_tolerance=_cfg.DURATION_TOLERANCE,
        )
    if texture_scales is None:
        dyn_scale, onset_scale = 20.0, 2.0
    else:
        dyn_scale, onset_scale = texture_scales
    values, _ = _pair_components(
        ta, tb, emb_a, emb_b, dyn_scale, onset_scale,
        flat_scale, transition_scale,
    )
    shares = config.resolved_weights()
    score = sum(shares[name] * values[name] for name in WEIGHT_NAMES)

    artist_a = _artist_tokens(ta.get("artist", ""))
    artist_b = _artist_tokens(tb.get("artist", ""))
    album_a = _norm_text(ta.get("album", ""))
    album_b = _norm_text(tb.get("album", ""))
    if album_a and album_b and album_a == album_b:
        score += config.album_penalty
    elif artist_a and artist_b and (artist_a & artist_b):
        score += config.artist_penalty
    dur_a = ta.get("duration_ms", 0) or 0
    dur_b = tb.get("duration_ms", 0) or 0
    if dur_a > 0 and dur_b > 0:
        rel_diff = abs(dur_a - dur_b) / max(dur_a, dur_b)
        if rel_diff > config.duration_tolerance:
            score += min(rel_diff * 0.5, 1.0) * 0.10
    return score


def _load_embedding(tid: str, db: dict):
    """Load MERT embedding from disk."""
    entry = db.get(tid)
    if not entry:
        return None
    ef = entry.get("embedding_file")
    if not ef:
        return None
    p = HOME_DIR / ef
    return np.load(str(p)).astype(np.float32) if p.exists() else None


_SORTING_CACHE = (
    {}
)  # {playlist_id: {"D": ndarray, "track_ids": list, ...}}


def _build_distance_matrix(
    track_indices: list, all_tracks: list, embeddings: list,
    texture_scales=None, flat_scale=0.01, transition_scale=0.25,
) -> "np.ndarray":
    """Build pairwise distance matrix for a list of tracks.

    Parameters
    ----------
    texture_scales : tuple[float, float] | None
        Per-playlist calibration divisors for dynamic_range and onset_str.
        Passed through to ``_track_distance()``.  If None, uses defaults.
    flat_scale : float
        Per-playlist flatness calibration divisor.  Defaults to 0.01.
    transition_scale : float
        Per-playlist MFCC cosine distance calibration divisor.  Defaults to 0.25.
    """
    n = len(track_indices)
    D = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            if i != j:
                D[i, j] = _track_distance(
                    all_tracks[track_indices[i]],
                    all_tracks[track_indices[j]],
                    embeddings[track_indices[i]],
                    embeddings[track_indices[j]],
                    texture_scales=texture_scales,
                    flat_scale=flat_scale,
                    transition_scale=transition_scale,
                )
    return D


# ── Distance matrix diagnostics ──────────────────────────────────────────────

def _compute_distance_stats(D: "np.ndarray") -> dict:
    """Compute summary statistics over the off-diagonal entries of D.

    Returns a dict with keys: min, max, mean, median, std, cv.
    ``cv`` is the coefficient of variation (std/mean) — a very low CV
    (e.g. < 0.15) warns that the matrix is nearly flat and SA has
    little signal to optimise against.
    """
    off_diag = D[D != 0]  # off-diagonal entries (diagonal is always 0)
    if len(off_diag) == 0:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0,
                "std": 0.0, "cv": 0.0, "n": 0}
    vals = off_diag.astype(np.float64)
    mean_v = float(np.mean(vals))
    std_v = float(np.std(vals))
    cv_v = std_v / mean_v if mean_v > 1e-9 else 0.0
    return {
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "mean": mean_v,
        "median": float(np.median(vals)),
        "std": std_v,
        "cv": cv_v,
        "n": len(vals),
    }


def _dump_distance_csv(
    D: "np.ndarray",
    track_names: list[str],
    track_ids: list[str],
    pl_id: str,
    cache_dir: pathlib.Path | None = None,
) -> str | None:
    """Write D to ``cache/<pl_id>_distance_matrix.csv`` with track name/ID headers.

    Returns the written file path on success, ``None`` on failure.
    """
    if cache_dir is None:
        cache_dir = _cfg.CACHE_DIR_DEFAULT
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        safe_pl_id = pl_id.replace("/", "_").replace("\\", "_")
        csv_path = cache_dir / f"{safe_pl_id}_distance_matrix.csv"
        n = D.shape[0]
        with open(str(csv_path), "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            # Header: empty corner cell + one column per track
            header = [""] + [
                f"{track_names[i] or '?'} [{track_ids[i][:12] if track_ids[i] else '?'}]"
                for i in range(n)
            ]
            writer.writerow(header)
            for i in range(n):
                row = [
                    f"{track_names[i] or '?'} [{track_ids[i][:12] if track_ids[i] else '?'}]"
                ] + [f"{float(D[i, j]):.6f}" if i != j else "0.000000" for j in range(n)]
                writer.writerow(row)
        logger.debug("Distance matrix dumped to %s", csv_path)
        return str(csv_path)
    except Exception:
        logger.exception("Failed to write distance matrix CSV")
        return None


_MPL_WARNED = False


def _render_distance_histogram(
    D: "np.ndarray",
    pl_id: str,
    cache_dir: pathlib.Path | None = None,
    bins: int = 12,
) -> str | None:
    """Render a histogram PNG of the off-diagonal distances.

    Saves to ``cache/<pl_id>_distance_hist.png``.  Uses a non-interactive
    matplotlib Agg backend so this works from a background thread.

    Returns the written file path on success, ``None`` on failure.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        global _MPL_WARNED
        if not _MPL_WARNED:
            _MPL_WARNED = True
            logger.warning("matplotlib unavailable (%s) — distance histograms disabled", exc)
        return None

    if cache_dir is None:
        cache_dir = _cfg.CACHE_DIR_DEFAULT
    try:
        off_diag = D[D != 0]
        if len(off_diag) == 0:
            return None

        cache_dir.mkdir(parents=True, exist_ok=True)
        safe_pl_id = pl_id.replace("/", "_").replace("\\", "_")
        png_path = cache_dir / f"{safe_pl_id}_distance_hist.png"

        fig, ax = plt.subplots(figsize=(5, 2.5))
        ax.hist(off_diag, bins=bins, color="#4A90D9", edgecolor="white", alpha=0.85)
        ax.set_xlabel("Distance")
        ax.set_ylabel("Count")
        ax.set_title(f"Distance histogram ({len(off_diag)} off-diagonal pairs)", fontsize=10)
        fig.tight_layout()
        fig.savefig(str(png_path), dpi=100)
        plt.close(fig)
        logger.debug("Distance histogram saved to %s", png_path)
        return str(png_path)
    except Exception:
        logger.exception("Failed to render distance histogram")
        return None
