import sqlite3
from pathlib import Path

from transient_finder.timeline import TimeWindow

JOBS_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patch_id TEXT NOT NULL,
    ra REAL NOT NULL,
    dec REAL NOT NULL,
    night TEXT NOT NULL,
    filtercode TEXT NOT NULL,
    field INTEGER NOT NULL,
    ccdid INTEGER NOT NULL,
    qid INTEGER NOT NULL,
    filefracday TEXT NOT NULL,
    irsa_frame_url TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL DEFAULT 'pending',
    raw_fits_path TEXT,
    error TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

CANDIDATES_SCHEMA = """
CREATE TABLE IF NOT EXISTS candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES jobs(id),
    patch_id TEXT NOT NULL,
    night TEXT NOT NULL,
    filtercode TEXT NOT NULL,
    x_image REAL,
    y_image REAL,
    ra REAL,
    dec REAL,
    flux_auto REAL,
    fluxerr_auto REAL,
    mag_auto REAL,
    magerr_auto REAL,
    fwhm_image REAL,
    flags INTEGER,
    class_star REAL,
    diff_image_path TEXT NOT NULL,
    obsmjd REAL,
    science_image_path TEXT,
    template_image_path TEXT,
    rb_score REAL,
    rb_scored_at TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

TRACKLETS_SCHEMA = """
CREATE TABLE IF NOT EXISTS tracklets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patch_id TEXT NOT NULL,
    filtercode TEXT NOT NULL,
    vra REAL,
    vdec REAL,
    ra_0 REAL,
    dec_0 REAL,
    ra_ref REAL,
    dec_ref REAL,
    tref REAL,
    tmin REAL,
    tmax REAL,
    sigma_vra REAL,
    sigma_vdec REAL,
    n INTEGER,
    n1 INTEGER,
    n2 INTEGER,
    n5 INTEGER,
    n10 INTEGER,
    candidate_ids TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

TRACKLET_SCORES_SCHEMA = """
CREATE TABLE IF NOT EXISTS tracklet_scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tracklet_id INTEGER NOT NULL REFERENCES tracklets(id),
    raw_json TEXT,
    noid_json TEXT,
    neo_score REAL,
    top_class TEXT,
    rms REAL,
    rms_prime REAL,
    worth_review INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


CAMPAIGNS_SCHEMA = """
CREATE TABLE IF NOT EXISTS campaigns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    start_utc TEXT NOT NULL,
    end_utc TEXT NOT NULL,
    region_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

# Reference images (amendment A4). Created now so the timeline audit (section T) can require
# every template to be a registered reference built entirely before its campaign window.
REFERENCES_SCHEMA = """
CREATE TABLE IF NOT EXISTS reference_images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    field INTEGER NOT NULL,
    ccdid INTEGER NOT NULL,
    qid INTEGER NOT NULL,
    filtercode TEXT NOT NULL,
    start_obs_utc TEXT NOT NULL,
    end_obs_utc TEXT NOT NULL,
    nframes INTEGER,
    url TEXT NOT NULL UNIQUE,
    path TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


# Tracklet membership with real referential integrity (amendment A1.3). Replaces the JSON
# tracklets.candidate_ids list, which could silently point at deleted candidates (risk #16).
# Deleting a candidate that a tracklet still uses now FAILS instead of orphaning the tracklet;
# deleting the tracklet itself removes its member rows.
TRACKLET_MEMBERS_SCHEMA = """
CREATE TABLE IF NOT EXISTS tracklet_members (
    tracklet_id INTEGER NOT NULL REFERENCES tracklets(id) ON DELETE CASCADE,
    candidate_id INTEGER NOT NULL REFERENCES candidates(id),
    PRIMARY KEY (tracklet_id, candidate_id)
);
"""


# Known solar-system objects predicted IN each frame by SkyBoT at its mid-exposure epoch
# (amendment A5.3) - the ground truth for recall and automatic labels.
KNOWN_OBJECTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS known_objects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES jobs(id),
    name TEXT NOT NULL,
    number TEXT,
    obj_type TEXT,
    ra REAL NOT NULL,
    dec REAL NOT NULL,
    v_mag REAL,
    posunc_arcsec REAL,
    ra_rate_arcsec_h REAL,
    dec_rate_arcsec_h REAL,
    x_image REAL,
    y_image REAL,
    epoch_mid_mjd REAL NOT NULL,
    UNIQUE (job_id, name)
);
"""

# One row per candidate (amendment H1): metrics that follow ZTF's own definitions (Explanatory
# Supplement §4 step 19, §9, §10.3), computed once so filters are re-applied without recomputing.
# Rows go with their candidate when a frame is reprocessed (ON DELETE CASCADE).
CANDIDATE_METRICS_SCHEMA = """
CREATE TABLE IF NOT EXISTS candidate_metrics (
    candidate_id INTEGER PRIMARY KEY REFERENCES candidates(id) ON DELETE CASCADE,
    nbad INTEGER,
    nneg INTEGER,
    sumrat REAL,
    snr REAL,
    elong REAL,
    fwhm REAL,
    fwhm_ratio REAL,
    b_ratio REAL,
    mindedge REAL,
    mask_or INTEGER,
    n_cr INTEGER,
    bright_star_g REAL,
    bright_star_sep_arcsec REAL,
    computed_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

# Gaia DR3 stars per ZTF quadrant (field, ccdid, qid), stored at the CATALOG epoch J2016.0 and
# propagated to each frame's own mid-exposure epoch when used (timeline rule T3). One query per
# quadrant serves the bright-star filter (H1) and star matching (A7.1).
QUADRANT_STARS_SCHEMA = """
CREATE TABLE IF NOT EXISTS quadrant_star_queries (
    field INTEGER NOT NULL, ccdid INTEGER NOT NULL, qid INTEGER NOT NULL,
    ra REAL NOT NULL, dec REAL NOT NULL, radius_deg REAL NOT NULL, g_max REAL NOT NULL,
    n_rows INTEGER NOT NULL, queried_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (field, ccdid, qid)
);
"""
TRACKLET_LINKS_SCHEMA = """
CREATE TABLE IF NOT EXISTS tracklet_links (
    arc_id INTEGER NOT NULL REFERENCES tracklets(id) ON DELETE CASCADE,
    tracklet_id INTEGER NOT NULL REFERENCES tracklets(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    mismatch_arcsec REAL,
    PRIMARY KEY (arc_id, tracklet_id)
);
"""
LINKING_RUNS_SCHEMA = """
CREATE TABLE IF NOT EXISTS linking_runs (
    campaign_id INTEGER NOT NULL REFERENCES campaigns(id),
    night TEXT NOT NULL,
    kind TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    n_tracklets INTEGER NOT NULL,
    n_inputs INTEGER,
    runtime_s REAL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (campaign_id, night, kind)
);
"""
# Trailed sources (amendment H5): one row per (merged) trail on a frame, members = its fragments.
TRAILS_SCHEMA = """
CREATE TABLE IF NOT EXISTS trails (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES jobs(id),
    seed_candidate_id INTEGER,
    x_image REAL, y_image REAL, ra REAL, dec REAL, epoch_mid_mjd REAL,
    length_px REAL, theta_deg REAL, pa_deg_mod180 REAL, length_arcsec REAL, rate_arcsec_h REAL,
    n_fragments INTEGER, flux REAL, mag REAL, aperture_radius_px REAL, aperture_correction REAL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""
TRAIL_MEMBERS_SCHEMA = """
CREATE TABLE IF NOT EXISTS trail_members (
    trail_id INTEGER NOT NULL REFERENCES trails(id) ON DELETE CASCADE,
    candidate_id INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
    PRIMARY KEY (trail_id, candidate_id)
);
"""
# Satellite / aircraft / meteor streaks per frame (amendment S): our detector, ZTF's bit-0 mask, or
# both; identification (S5) and the user's confirmation (S6) are stored on the same row.
STREAKS_SCHEMA = """
CREATE TABLE IF NOT EXISTS streaks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES jobs(id),
    source TEXT NOT NULL,
    x0 REAL, y0 REAL, x1 REAL, y1 REAL, ra0 REAL, dec0 REAL, ra1 REAL, dec1 REAL,
    angle_deg REAL, length_px REAL, width_fwhm_px REAL, peak_dn REAL, line_snr REAL,
    shutter_open_mjd REAL, shutter_close_mjd REAL,
    classification TEXT,
    identified_norad INTEGER, identified_name TEXT, ident_offset_arcsec REAL, ident_angle_diff_deg REAL,
    ident_status TEXT, ident_detail TEXT,
    user_label TEXT, user_labeled_at TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""
# H3 review queue: a stratified, seeded sample of candidates for the user to label in the dashboard.
REVIEW_QUEUE_SCHEMA = """
CREATE TABLE IF NOT EXISTS review_queue (
    candidate_id INTEGER PRIMARY KEY REFERENCES candidates(id) ON DELETE CASCADE,
    stratum TEXT NOT NULL,
    seed INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""
# A10.2: one row per pipeline stage run, shown in the dashboard's Progress tab.
RUNS_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id INTEGER REFERENCES campaigns(id),
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL DEFAULT (datetime('now')),
    finished_at TEXT,
    seconds REAL,
    summary TEXT
);
"""
# Plan revalidation_2026-11-01 (R3): the latest assessment of each published object's campaign.
REVALIDATION_SCHEMA = """
CREATE TABLE IF NOT EXISTS revalidation_results (
    campaign_id INTEGER PRIMARY KEY REFERENCES campaigns(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    target TEXT NOT NULL,
    tier TEXT NOT NULL,
    score REAL,
    published_json TEXT NOT NULL,
    result_json TEXT NOT NULL,
    assessed_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""
QUADRANT_STARS_ROWS_SCHEMA = """
CREATE TABLE IF NOT EXISTS quadrant_stars (
    field INTEGER NOT NULL, ccdid INTEGER NOT NULL, qid INTEGER NOT NULL,
    source_id TEXT NOT NULL, ra REAL NOT NULL, dec REAL NOT NULL,
    pmra REAL, pmdec REAL, g_mag REAL,
    PRIMARY KEY (field, ccdid, qid, source_id)
);
"""


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection with the WAL concurrency pragmas verified in
    experiments/sqlite_concurrency_test/ — safe for a daemon writer + dashboard reader/writer."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # wait up to 60 s for another writer instead of failing after sqlite3's default 5 s
    conn = sqlite3.connect(db_path, timeout=60.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    # SQLite does not enforce REFERENCES clauses unless this is set on EVERY connection
    # (amendment A1.3) - without it the schema's foreign keys were documentation only.
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.row_factory = sqlite3.Row
    return conn


def _add_column_if_missing(conn: sqlite3.Connection, table: str, column: str, coltype: str) -> None:
    existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {coltype}")


def init_schema(conn: sqlite3.Connection) -> None:
    conn.execute(JOBS_SCHEMA)
    conn.execute(CANDIDATES_SCHEMA)
    conn.execute(TRACKLETS_SCHEMA)
    conn.execute(TRACKLET_SCORES_SCHEMA)
    _add_column_if_missing(conn, "jobs", "obsmjd", "REAL")
    _add_column_if_missing(conn, "candidates", "obsmjd", "REAL")
    _add_column_if_missing(conn, "tracklet_scores", "error", "TEXT")
    _add_column_if_missing(conn, "candidates", "science_image_path", "TEXT")
    _add_column_if_missing(conn, "candidates", "template_image_path", "TEXT")
    _add_column_if_missing(conn, "candidates", "rb_score", "REAL")
    _add_column_if_missing(conn, "candidates", "rb_scored_at", "TEXT")
    _add_column_if_missing(conn, "candidates", "skybot_match", "TEXT")
    _add_column_if_missing(conn, "candidates", "skybot_sep_arcsec", "REAL")
    _add_column_if_missing(conn, "candidates", "gaia_source_id", "TEXT")
    _add_column_if_missing(conn, "candidates", "gaia_sep_arcsec", "REAL")
    _add_column_if_missing(conn, "candidates", "tle_match", "TEXT")
    _add_column_if_missing(conn, "candidates", "tle_sep_arcmin", "REAL")
    _add_column_if_missing(conn, "candidates", "match_status", "TEXT")
    _add_column_if_missing(conn, "candidates", "crossref_checked_at", "TEXT")
    _add_column_if_missing(conn, "candidates", "label", "TEXT")
    _add_column_if_missing(conn, "candidates", "labeled_at", "TEXT")
    # Timeline core (amendment section T): one epoch convention (mid-exposure UTC) everywhere.
    conn.execute(CAMPAIGNS_SCHEMA)
    conn.execute(REFERENCES_SCHEMA)
    _add_column_if_missing(conn, "jobs", "campaign_id", "INTEGER REFERENCES campaigns(id)")
    _add_column_if_missing(conn, "jobs", "epoch_mid_mjd", "REAL")
    _add_column_if_missing(conn, "jobs", "epoch_source", "TEXT")
    _add_column_if_missing(conn, "candidates", "epoch_mid_mjd", "REAL")
    _add_column_if_missing(conn, "candidates", "crossref_epoch_mjd", "REAL")
    _add_column_if_missing(conn, "candidates", "tle_epoch_mjd", "REAL")
    _add_column_if_missing(conn, "candidates", "tle_check_status", "TEXT")
    _add_column_if_missing(conn, "jobs", "attempts", "INTEGER NOT NULL DEFAULT 0")
    # Which IRSA reference image (amendment A4) the difference image was made against - the
    # audit checks this link against the campaign window, not file names.
    _add_column_if_missing(conn, "jobs", "reference_image_id", "INTEGER REFERENCES reference_images(id)")
    _add_column_if_missing(conn, "candidates", "reference_image_id", "INTEGER REFERENCES reference_images(id)")
    conn.execute(TRACKLET_MEMBERS_SCHEMA)
    conn.execute(KNOWN_OBJECTS_SCHEMA)
    # ZTF bit 25 frames used for astrometry only (user decision 2026-10-31)
    _add_column_if_missing(conn, "jobs", "photometry_unreliable", "INTEGER NOT NULL DEFAULT 0")
    _add_column_if_missing(conn, "candidates", "photometry_unreliable", "INTEGER NOT NULL DEFAULT 0")
    # IRSA archive-metadata INFOBITS: ZTF assigns bit 25 (and here 26) AFTER archival analysis and
    # the FITS header does not always carry them (real: jobs 35/39 archive 25, header 0) -
    # the quality gate uses header OR archive (amendment A5, 2026-10-31).
    _add_column_if_missing(conn, "jobs", "archive_infobits", "INTEGER")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_tracklet_members_candidate ON tracklet_members(candidate_id)")
    # Classical false-positive filters (amendment H1): SExtractor shape (elongation, trail angle),
    # stored metrics, and the filter outcome. rejection_reason NULL = not filtered yet, '' = passed.
    _add_column_if_missing(conn, "candidates", "a_image", "REAL")
    _add_column_if_missing(conn, "candidates", "b_image", "REAL")
    _add_column_if_missing(conn, "candidates", "theta_image", "REAL")
    _add_column_if_missing(conn, "candidates", "rejection_reason", "TEXT")
    _add_column_if_missing(conn, "candidates", "trail_candidate", "INTEGER NOT NULL DEFAULT 0")
    _add_column_if_missing(conn, "candidates", "filtered_at", "TEXT")
    _add_column_if_missing(conn, "jobs", "mask_path", "TEXT")
    conn.execute(CANDIDATE_METRICS_SCHEMA)
    _add_column_if_missing(conn, "candidate_metrics", "fwhm_ratio", "REAL")
    _add_column_if_missing(conn, "candidate_metrics", "b_ratio", "REAL")
    _add_column_if_missing(conn, "candidate_metrics", "trail_len_ratio", "REAL")
    conn.execute(QUADRANT_STARS_SCHEMA)
    conn.execute(QUADRANT_STARS_ROWS_SCHEMA)
    # Linking that can find asteroids (amendment A6): nightly tracklets and cross-night arcs in the
    # same table (kind), keyed for idempotent re-runs by (campaign, night, kind, config hash).
    for column, coltype in [("campaign_id", "INTEGER REFERENCES campaigns(id)"), ("night", "TEXT"),
                            ("kind", "TEXT"), ("linker", "TEXT"), ("config_hash", "TEXT"),
                            ("rms_arcsec", "REAL"), ("ra_rate_arcsec_h", "REAL"), ("dec_rate_arcsec_h", "REAL"),
                            ("sigma_rate_arcsec_h", "REAL"), ("epoch_mid_mjd", "REAL"), ("ra_mid", "REAL"),
                            ("dec_mid", "REAL"), ("n_frames", "INTEGER"), ("filters", "TEXT"),
                            ("braai_max", "REAL"), ("braai_n_real", "INTEGER"), ("confidence", "TEXT")]:
        _add_column_if_missing(conn, "tracklets", column, coltype)
    conn.execute(TRACKLET_LINKS_SCHEMA)
    conn.execute(LINKING_RUNS_SCHEMA)
    _add_column_if_missing(conn, "candidates", "stationary", "INTEGER")
    conn.execute(TRAILS_SCHEMA)
    conn.execute(TRAIL_MEMBERS_SCHEMA)
    conn.execute(STREAKS_SCHEMA)
    for column in ("pred_ra0", "pred_dec0", "pred_ra1", "pred_dec1"):   # S6: predicted track over the exposure
        _add_column_if_missing(conn, "streaks", column, "REAL")
    _add_column_if_missing(conn, "streaks", "pred_track_json", "TEXT")   # S6: predicted path across the frame
    _add_column_if_missing(conn, "candidates", "on_streak", "INTEGER")
    _add_column_if_missing(conn, "jobs", "streaks_checked_at", "TEXT")
    # A7: a frame with no known_objects rows is only 'nothing there' if SkyBoT was asked
    _add_column_if_missing(conn, "jobs", "known_objects_queried_at", "TEXT")
    _add_column_if_missing(conn, "jobs", "trails_measured_at", "TEXT")
    conn.execute(RUNS_SCHEMA)
    conn.execute(REVALIDATION_SCHEMA)
    _add_column_if_missing(conn, "candidates", "match_detail", "TEXT")
    _add_column_if_missing(conn, "candidates", "auto_label", "TEXT")
    _add_column_if_missing(conn, "candidates", "auto_label_reason", "TEXT")
    conn.execute(REVIEW_QUEUE_SCHEMA)
    conn.commit()


def add_tracklet_members(conn: sqlite3.Connection, tracklet_id: int, candidate_ids: list[int]) -> None:
    conn.executemany("INSERT INTO tracklet_members (tracklet_id, candidate_id) VALUES (?, ?)",
                     [(tracklet_id, int(c)) for c in candidate_ids])


def tracklet_candidate_ids(conn: sqlite3.Connection, tracklet_id: int) -> list[int]:
    return [r[0] for r in conn.execute(
        "SELECT candidate_id FROM tracklet_members WHERE tracklet_id = ? ORDER BY candidate_id",
        (tracklet_id,))]


def delete_tracklets(conn: sqlite3.Connection, tracklet_ids: list[int]) -> None:
    """Remove tracklets with their scores and members (members cascade)."""
    for tid in tracklet_ids:
        conn.execute("DELETE FROM tracklet_scores WHERE tracklet_id = ?", (tid,))
        conn.execute("DELETE FROM tracklets WHERE id = ?", (tid,))


def get_campaign(conn: sqlite3.Connection, name: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM campaigns WHERE name = ?", (name,)).fetchone()


def campaign_window(campaign_row: sqlite3.Row) -> TimeWindow:
    return TimeWindow.from_iso(campaign_row["start_utc"], campaign_row["end_utc"])
