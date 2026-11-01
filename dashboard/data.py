"""Dashboard queries (amendment A8) - plain functions over the DB, no Streamlit, so every tab's data is
unit-testable. Everything is filtered by campaign (A8.5: the campaign window, timeline rule T3)."""
import sqlite3


def campaigns(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM campaigns ORDER BY start_utc").fetchall()


def progress(conn: sqlite3.Connection, campaign_id: int) -> dict:
    q = lambda sql: [dict(r) for r in conn.execute(sql, (campaign_id,))]
    return {
        "jobs": q("SELECT filtercode, status, COUNT(*) AS n FROM jobs WHERE campaign_id = ? GROUP BY 1, 2 ORDER BY 1, 2"),
        "candidates": q("""SELECT COUNT(*) AS candidates, SUM(c.rejection_reason = '') AS passed_h1, SUM(c.trail_candidate) AS trails,
                                  SUM(c.rb_score IS NOT NULL) AS braai_scored, SUM(c.crossref_checked_at IS NOT NULL) AS crossref,
                                  SUM(c.auto_label IS NOT NULL) AS auto_labelled, SUM(c.label IS NOT NULL) AS user_labelled
                           FROM candidates c JOIN jobs j ON j.id = c.job_id WHERE j.campaign_id = ?"""),
        "match_status": q("""SELECT c.match_status, COUNT(*) AS n FROM candidates c JOIN jobs j ON j.id = c.job_id
                             WHERE j.campaign_id = ? GROUP BY 1 ORDER BY 2 DESC"""),
        "tracklets": q("""SELECT kind, confidence, COUNT(*) AS n FROM tracklets WHERE campaign_id = ? GROUP BY 1, 2 ORDER BY 1, 2"""),
        "streaks": q("""SELECT s.ident_status, COUNT(*) AS n FROM streaks s JOIN jobs j ON j.id = s.job_id WHERE j.campaign_id = ?
                        GROUP BY 1"""),
        "runs": q("SELECT * FROM runs WHERE campaign_id = ? ORDER BY id DESC LIMIT 20") if _has_table(conn, "runs") else [],
    }


def _has_table(conn, name) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone() is not None


def tracklets(conn: sqlite3.Connection, campaign_id: int, kind: str, confidence: str | None) -> list[sqlite3.Row]:
    sql = ("SELECT t.*, s.neo_score, s.top_class FROM tracklets t LEFT JOIN tracklet_scores s ON s.tracklet_id = t.id "
           "WHERE t.campaign_id = ? AND t.kind = ?")
    params = [campaign_id, kind]
    if confidence:
        sql += " AND t.confidence = ?"
        params.append(confidence)
    return conn.execute(sql + " ORDER BY t.confidence = 'high' DESC, t.n DESC, t.id", params).fetchall()


def tracklet_members(conn: sqlite3.Connection, tracklet_id: int) -> list[sqlite3.Row]:
    """The tracklet's detections in time order, with their frame and any trail measurement."""
    return conn.execute("""SELECT c.*, j.raw_fits_path, j.mask_path, t.length_px AS trail_length_px, t.theta_deg AS trail_theta_deg
                           FROM tracklet_members m JOIN candidates c ON c.id = m.candidate_id JOIN jobs j ON j.id = c.job_id
                           LEFT JOIN trail_members tm ON tm.candidate_id = c.id LEFT JOIN trails t ON t.id = tm.trail_id
                           WHERE m.tracklet_id = ? ORDER BY c.epoch_mid_mjd""", (tracklet_id,)).fetchall()


def arc_nights(conn: sqlite3.Connection, arc_id: int) -> list[sqlite3.Row]:
    return conn.execute("""SELECT n.* FROM tracklet_links l JOIN tracklets n ON n.id = l.tracklet_id
                           WHERE l.arc_id = ? ORDER BY l.position""", (arc_id,)).fetchall()


def stationary_groups(conn: sqlite3.Connection, campaign_id: int, radius_arcsec: float = 1.5, min_detections: int = 2) -> list[list[sqlite3.Row]]:
    """A8.2: H1-passed detections flagged stationary with no Gaia star, grouped by position across
    every frame of the campaign (greedy, within radius_arcsec). Groups of >= min_detections, most first."""
    rows = conn.execute("""SELECT c.*, j.raw_fits_path FROM candidates c JOIN jobs j ON j.id = c.job_id
                           WHERE j.campaign_id = ? AND c.stationary = 1 AND c.rejection_reason = '' AND c.gaia_source_id IS NULL
                           ORDER BY c.dec""", (campaign_id,)).fetchall()
    import numpy as np
    from scipy.spatial import cKDTree
    if not rows:
        return []
    ra, dec = np.radians([r["ra"] for r in rows]), np.radians([r["dec"] for r in rows])
    xyz = np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    tree = cKDTree(xyz)
    chord = 2 * np.sin(np.radians(radius_arcsec / 3600) / 2)
    used, groups = set(), []
    for i in range(len(rows)):
        if i in used:
            continue
        members = [k for k in tree.query_ball_point(xyz[i], chord) if k not in used]
        used.update(members)
        if len(members) >= min_detections:
            groups.append(sorted((rows[k] for k in members), key=lambda r: r["epoch_mid_mjd"]))
    return sorted(groups, key=len, reverse=True)


def streaks(conn: sqlite3.Connection, campaign_id: int) -> list[sqlite3.Row]:
    return conn.execute("""SELECT s.*, j.raw_fits_path, j.mask_path, j.night, j.filtercode FROM streaks s JOIN jobs j ON j.id = s.job_id
                           WHERE j.campaign_id = ? ORDER BY s.length_px DESC""", (campaign_id,)).fetchall()


def label_streak(conn: sqlite3.Connection, streak_id: int, label: str) -> None:
    conn.execute("UPDATE streaks SET user_label = ?, user_labeled_at = datetime('now') WHERE id = ?", (label, streak_id))
    conn.commit()


def review_queue(conn: sqlite3.Connection, campaign_id: int, only_unlabelled: bool) -> list[sqlite3.Row]:
    sql = """SELECT c.*, q.stratum FROM review_queue q JOIN candidates c ON c.id = q.candidate_id JOIN jobs j ON j.id = c.job_id
             WHERE j.campaign_id = ?"""
    if only_unlabelled:
        sql += " AND c.label IS NULL"
    return conn.execute(sql + " ORDER BY q.stratum, c.id", (campaign_id,)).fetchall()


def label_candidate(conn: sqlite3.Connection, candidate_id: int, label: str) -> None:
    conn.execute("UPDATE candidates SET label = ?, labeled_at = datetime('now') WHERE id = ?", (label, candidate_id))
    conn.commit()


def candidate(conn: sqlite3.Connection, candidate_id: int) -> sqlite3.Row | None:
    return conn.execute("""SELECT c.*, m.*, j.raw_fits_path, j.mask_path FROM candidates c JOIN jobs j ON j.id = c.job_id
                           LEFT JOIN candidate_metrics m ON m.candidate_id = c.id WHERE c.id = ?""", (candidate_id,)).fetchone()


def frame_streaks(conn: sqlite3.Connection, job_id: int) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM streaks WHERE job_id = ?", (job_id,)).fetchall()


def revalidation_results(conn: sqlite3.Connection) -> list[dict]:
    """Plan revalidation_2026-11-01 (R4): every assessed published object, NEOs then SNe, by rank."""
    if not _has_table(conn, "revalidation_results"):
        return []
    import json
    rows = conn.execute("SELECT r.*, c.name AS campaign_name FROM revalidation_results r JOIN campaigns c ON c.id = r.campaign_id").fetchall()
    out = [dict(r) | {"published": json.loads(r["published_json"]), "result": json.loads(r["result_json"])} for r in rows]
    return sorted(out, key=lambda r: (r["kind"] != "neo", r["published"].get("rank") or 0))


def frame_and_candidate(conn: sqlite3.Connection, job_id: int, candidate_id: int | None) -> tuple[sqlite3.Row | None, sqlite3.Row | None]:
    job = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    cand = conn.execute("SELECT * FROM candidates WHERE id = ?", (candidate_id,)).fetchone() if candidate_id else None
    return job, cand
