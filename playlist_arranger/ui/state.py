"""Global reactive state for the Playlist Arranger NiceGUI app."""

import logging
import pathlib
import threading

from playlist_arranger.config import LOW_SIGNAL_RMS_DB_THRESHOLD

logger = logging.getLogger(__name__)

# ─── Playlist state ──────────────────────────────────────────────────────────
current_playlist_id: str | None = None
current_playlist_name: str | None = None
current_playlist_source: str | None = None  # "spotify" or "local"
current_tracks: list = []
current_descs: list = []
current_anchor_plan: list = []
current_sorted_descs: list = []

# ─── Shared playlist selection (same playlist selected across all pages) ──────
selected_playlist_id: str | None = None
_UI_STATE_FILE = "ui_state.json"


def _ui_state_path() -> pathlib.Path:
    from playlist_arranger.config import CACHE_DIR_DEFAULT

    return pathlib.Path(CACHE_DIR_DEFAULT) / _UI_STATE_FILE


def get_selected_playlist_id() -> str | None:
    """Return the shared Anchors/Sorting playlist selection, restoring it from disk."""
    global selected_playlist_id
    if selected_playlist_id is None:
        try:
            import json as _json

            path = _ui_state_path()
            if path.exists():
                selected_playlist_id = _json.loads(path.read_text(encoding="utf-8")).get("selected_playlist_id")
        except Exception:
            logger.debug("Could not read %s", _UI_STATE_FILE, exc_info=True)
    return selected_playlist_id


def set_selected_playlist_id(pl_id: str | None) -> None:
    """Remember the shared playlist selection in memory and in cache/ui_state.json."""
    global selected_playlist_id
    selected_playlist_id = pl_id or None
    if not pl_id:
        return
    try:
        from playlist_arranger.cache.store import atomic_write_json

        atomic_write_json(_ui_state_path(), {"selected_playlist_id": pl_id})
    except Exception:
        logger.debug("Could not write %s", _UI_STATE_FILE, exc_info=True)

# ─── Spotify state ──────────────────────────────────────────────────────────
sp = None  # spotipy.Spotify instance
spotify_device_id: str | None = None
spotify_user_id: str | None = None
spotify_market: str | None = None  # user account country (ISO-3166-1 alpha-2)
spotify_product: str | None = None  # "premium" / "free" / "open" / None

# ─── Audio capture state ────────────────────────────────────────────────────
audio_capture_active: bool = False
pa = None
stream = None
audio_capture_device_index: int | None = None  # selected audio input device (last enumeration)
audio_capture_device_name: str | None = None   # stable device identity (indices shift between enumerations)

# ─── Settings ───────────────────────────────────────────────────────────────
settings = None  # config.Settings instance, loaded lazily


def get_settings():
    """Lazy-load settings."""
    global settings
    if settings is None:
        from playlist_arranger.config import load_settings

        settings = load_settings()
    return settings


analysis_queue: list = []
analysis_queue_lock = threading.Lock()
analysis_current_track_id: str | None = None  # set ONLY when worker starts after coverage passes

# Batch-analysis failures for the CURRENT/last run: track_id → reason
# ("low_signal", "insufficient_coverage", "empty_buffer").  The track stays in
# the queue and the queue table shows "failed: <reason>" for it instead of the
# normal DB status.  Cleared when a new batch starts / on a successful analysis.
analysis_failed_reasons: dict = {}


def mark_analysis_failed(track_id: str, reason: str):
    """Record why *track_id* could not be analysed (shown in the queue table)."""
    if track_id:
        analysis_failed_reasons[track_id] = reason


def clear_analysis_failed(track_id: str | None = None):
    """Forget the failure reason for *track_id* (or for every track when None)."""
    if track_id is None:
        analysis_failed_reasons.clear()
    else:
        analysis_failed_reasons.pop(track_id, None)


def get_analysis_failed_reason(track_id: str | None) -> str | None:
    """Return the recorded failure reason for *track_id*, or None."""
    if not track_id:
        return None
    return analysis_failed_reasons.get(track_id)


def clear_playlist():
    """Reset current playlist state."""
    global current_playlist_id, current_playlist_name, current_playlist_source
    global current_tracks, current_descs, current_anchor_plan, current_sorted_descs
    current_playlist_id = None
    current_playlist_name = None
    current_playlist_source = None
    current_tracks = []
    current_descs = []
    current_anchor_plan = []
    current_sorted_descs = []


# ─── Analysis Queue persistence ─────────────────────────────────────────────
_QUEUE_FILE: str | None = None


def _get_queue_path() -> str:
    """Return path to the analysis queue JSON file."""
    global _QUEUE_FILE
    if _QUEUE_FILE is None:
        from playlist_arranger.config import CACHE_DIR_DEFAULT

        _QUEUE_FILE = str(CACHE_DIR_DEFAULT / "analysis_queue.json")
    return _QUEUE_FILE


def save_analysis_queue():
    """Persist the analysis queue to disk atomically."""
    from playlist_arranger.cache.store import atomic_write_json

    atomic_write_json(pathlib.Path(_get_queue_path()), analysis_queue)


def load_analysis_queue():
    """Load the analysis queue from disk (called on startup)."""
    global analysis_queue
    import pathlib as _pl

    qf = _pl.Path(_get_queue_path())
    if qf.exists():
        try:
            import json as _json

            data = _json.loads(qf.read_text(encoding="utf-8"))
            if isinstance(data, list):
                analysis_queue[:] = data
        except Exception:
            logger.exception("Failed to load analysis queue from disk")


def has_playlist() -> bool:
    return current_playlist_id is not None and len(current_tracks) > 0


def has_descriptions() -> bool:
    return len(current_descs) > 0


def has_anchor_plan() -> bool:
    return len(current_anchor_plan) > 0


# ─── Expected feature keys (from audio/features.py _extract_features_full) ─────
_EXPECTED_FEATURE_KEYS = frozenset({
    "bpm", "beat_reg", "centroid_hz", "rolloff_hz", "bandwidth_hz", "zcr",
    "onset_str", "bass", "mid", "high", "chroma_key", "chroma_idx",
    "chroma_vals", "mode", "camelot", "mfcc13", "flatness", "harm_ratio",
    "dynamic_range", "chroma_cens", "tempo_complexity", "mfcc20",
    "rms_db", "rms_norm",
})


# ─── Status constants (shared across all pages / test code) ─────────────────
STATUS_OK = "✓ OK"
STATUS_NOT_IN_DB = "✗ Not in DB"
STATUS_CORRUPT = "✗ Corrupt DB entry"
STATUS_NO_EMBEDDING = "✗ No embedding"
STATUS_EMBEDDING_MISSING = "✗ Embedding file missing"
STATUS_INCOMPLETE = "✗ Incomplete features"
STATUS_DURATION_MISMATCH = "✗ Duration mismatch"
STATUS_MISSING_ID = "✗ Missing ID"
STATUS_LOW_SIGNAL = "✗ Low signal — check capture device"


def get_track_status(track: dict) -> str:
    """Unified per-track status check used by playlist tables, queue table, and TrackTable.

    Evaluates in priority order (first failure wins):
      1. Not in DB        → "✗ Not in DB"
      2. Corrupt DB entry → "✗ Corrupt DB entry"
      3. No embedding ref → "✗ No embedding"
      4. Embedding missing → "✗ Embedding file missing"
      5. No features       → "✗ Incomplete features"
      6. Missing feature keys → "✗ Incomplete features"
      7. Duration mismatch → "✗ Duration mismatch"
      All pass → "✓ OK"
    """
    from playlist_arranger.database import db as _db
    from playlist_arranger.config import load_settings, DURATION_TOLERANCE
    import pathlib as _pl

    tid = track.get("id", "")
    if not tid:
        return STATUS_MISSING_ID

    entry = _db.get_track(tid)

    # 1. Not in DB
    if entry is None:
        return STATUS_NOT_IN_DB

    # Edge case: entry is not a dict or is empty
    if not isinstance(entry, dict) or not entry:
        return STATUS_CORRUPT

    # 3. No embedding reference
    emb_file = entry.get("embedding_file")
    if not emb_file:
        return STATUS_NO_EMBEDDING

    # 4. Embedding file path set but file missing/corrupt
    s = load_settings()
    emb_path = _pl.Path(s.embeds_dir / f"{tid}.npy")
    if not emb_path.exists():
        return STATUS_EMBEDDING_MISSING

    # 5. No features dict
    features = entry.get("features")
    if not isinstance(features, dict) or not features:
        return STATUS_INCOMPLETE

    # 6. Check for complete feature key set
    existing_keys = set(features.keys())
    if not _EXPECTED_FEATURE_KEYS.issubset(existing_keys):
        return STATUS_INCOMPLETE

    # 7. Duration mismatch
    real_dur = track.get("duration_ms", 0)
    stored_dur = entry.get("duration_ms", 0)
    if real_dur > 0 and stored_dur > 0:
        diff = abs(stored_dur - real_dur) / real_dur
        if diff > DURATION_TOLERANCE:
            return STATUS_DURATION_MISMATCH

    # 8. Audio level check — verify captured audio is loud enough to be real
    # music, not silence/noise from the wrong capture device.  Aligned with
    # the silence-gate constant in config.py (SILENCE_RMS_THRESHOLD = 0.001
    # linear → -60 dB).  We use -50 dB as the validation threshold:
    # real music typically sits at -20 to -3 dB; room noise / wrong-device
    # silence is much lower.
    rms_db = features.get("rms_db")
    if rms_db is not None and isinstance(rms_db, (int, float)) and rms_db < LOW_SIGNAL_RMS_DB_THRESHOLD:
        return STATUS_LOW_SIGNAL

    return STATUS_OK


def get_track_status_with_desc(track: dict) -> dict:
    """Return both track status AND desc fields from a single DB read.

    Returns a dict with keys:
        status: str        — same result as get_track_status()
        desc_icon: str     — "auto_stories" or "menu_book"
        desc_color: str    — "green" / "yellow" / "red" / "gray"
        desc_caption: str  — e.g. "2mo 14d ago" or "No description"
        desc: str          — "✓" or "—"
        entry: dict|None   — raw DB entry (for callers that need more fields)

    Avoids a second _db.get_track() round-trip when both status and desc
    are needed for the same row (playlist/queue table builds).
    """
    from playlist_arranger.database import db as _db
    from playlist_arranger.analysis.desc_status import get_desc_age_info
    from playlist_arranger.config import load_settings, DURATION_TOLERANCE
    import pathlib as _pl

    tid = track.get("id", "")
    entry = _db.get_track(tid)
    status = _compute_status(track, entry)

    # Desc fields from the same entry
    desc_text = entry.get("desc_text") if isinstance(entry, dict) else None
    desc_generated_at = entry.get("desc_generated_at") if isinstance(entry, dict) else None
    desc_info = get_desc_age_info(desc_text, desc_generated_at)

    return {
        "status": status,
        "desc_icon": "auto_stories" if desc_info.has_desc else "menu_book",
        "desc_color": desc_info.color,
        "desc_caption": desc_info.caption,
        "desc": "✓" if desc_info.has_desc else "—",
        "entry": entry,
    }


def _compute_status(track: dict, entry: dict | None) -> str:
    """Core status computation from a pre-fetched DB entry (avoids duplicate read)."""
    from playlist_arranger.config import load_settings, DURATION_TOLERANCE
    import pathlib as _pl

    tid = track.get("id", "")
    if not tid:
        return STATUS_MISSING_ID

    # 1. Not in DB
    if entry is None:
        return STATUS_NOT_IN_DB

    # Edge case: entry is not a dict or is empty
    if not isinstance(entry, dict) or not entry:
        return STATUS_CORRUPT

    # 3. No embedding reference
    emb_file = entry.get("embedding_file")
    if not emb_file:
        return STATUS_NO_EMBEDDING

    # 4. Embedding file path set but file missing/corrupt
    s = load_settings()
    emb_path = _pl.Path(s.embeds_dir / f"{tid}.npy")
    if not emb_path.exists():
        return STATUS_EMBEDDING_MISSING

    # 5. No features dict
    features = entry.get("features")
    if not isinstance(features, dict) or not features:
        return STATUS_INCOMPLETE

    # 6. Check for complete feature key set
    existing_keys = set(features.keys())
    if not _EXPECTED_FEATURE_KEYS.issubset(existing_keys):
        return STATUS_INCOMPLETE

    # 7. Duration mismatch
    real_dur = track.get("duration_ms", 0)
    stored_dur = entry.get("duration_ms", 0)
    if real_dur > 0 and stored_dur > 0:
        diff = abs(stored_dur - real_dur) / real_dur
        if diff > DURATION_TOLERANCE:
            return STATUS_DURATION_MISMATCH

    # 8. Audio level check
    rms_db = features.get("rms_db")
    if rms_db is not None and isinstance(rms_db, (int, float)) and rms_db < LOW_SIGNAL_RMS_DB_THRESHOLD:
        return STATUS_LOW_SIGNAL

    return STATUS_OK


# Backward-compatible alias used by components/track_table.py and main.py
def get_track_needs_analysis(track_id: str, real_duration_ms=None) -> str | None:
    """Legacy wrapper — delegates to get_track_status() with minimal track dict."""
    track = {"id": track_id}
    if real_duration_ms is not None:
        track["duration_ms"] = real_duration_ms
    status = get_track_status(track)
    if status == STATUS_OK:
        return None
    # Map new status strings to legacy reasons
    return status.replace("✗ ", "")
