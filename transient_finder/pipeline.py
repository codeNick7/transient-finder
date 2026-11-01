"""A10 orchestrator: every stage of a campaign, in dependency order, each an idempotent script run as
a subprocess (so the characterisation-tested scripts are exactly what runs). Resumable: a re-run
skips work already done (each stage's own rule) and a failed stage stops the run, recorded in the
`runs` table with its output tail. A lock file per campaign prevents two concurrent runs; output
goes to a rotating log per campaign.

Order (data dependencies): download -> detect (process_band per band) -> classify (braai) ->
streaks -> gaia stars -> filters (need streaks + bright stars) -> trails -> link -> SkyBoT ->
cross-reference (needs SkyBoT, stars, tracklets, trails) -> satellite identification -> auto labels
-> timeline audit.
"""
import json
import logging
import logging.handlers
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from transient_finder.config import REPO_ROOT

STAGES = ("download", "detect", "classify", "streaks", "stars", "filter", "trails", "link", "skybot", "crossref",
          "identify", "label", "audit")


class Locked(Exception):
    pass


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class CampaignLock:
    """logs/locks/<campaign>.lock holding the owner's pid; a lock whose pid is gone is stale and
    taken over (reported)."""

    def __init__(self, root: Path, campaign: str):
        self.path = Path(root) / "locks" / f"{campaign}.lock"
        self.stale_taken_over = False

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            try:
                pid = int(self.path.read_text().strip() or 0)
            except ValueError:
                pid = 0
            if pid and _pid_alive(pid):
                raise Locked(f"campaign already running (pid {pid}, lock {self.path})")
            self.stale_taken_over = True
        self.path.write_text(str(os.getpid()))
        return self

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)


def logger_for(root: Path, campaign: str) -> logging.Logger:
    log = logging.getLogger(f"tf.pipeline.{campaign}")
    if not log.handlers:
        Path(root).mkdir(parents=True, exist_ok=True)
        h = logging.handlers.RotatingFileHandler(Path(root) / f"{campaign}.log", maxBytes=5_000_000, backupCount=5)
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
    return log


def stage_commands(conn: sqlite3.Connection, campaign: sqlite3.Row, stage: str, mpc_truth: dict, force: bool) -> list[list[str]]:
    py, name = sys.executable, campaign["name"]
    s = lambda script, *a: [py, "-W", "ignore", str(REPO_ROOT / "scripts" / script), *a]
    bands = conn.execute("SELECT DISTINCT patch_id, filtercode FROM jobs WHERE campaign_id = ? ORDER BY 1, 2", (campaign["id"],)).fetchall()
    f = ["--force"] if force else []
    if stage == "download":
        return [s("download_pending.py")]
    if stage == "detect":
        return [s("process_band.py", "--patch-id", b[0], "--filtercode", b[1]) for b in bands]
    if stage == "classify":
        return [s("classify_candidates.py", "--patch-id", b[0], "--filtercode", b[1]) for b in bands]
    if stage == "streaks":
        return [s("detect_streaks.py", "--campaign", name, *f)]
    if stage == "stars":
        return [s("fetch_quadrant_stars.py", "--campaign", name)]
    if stage == "filter":
        return [s("filter_candidates.py", "--campaign", name)]
    if stage == "trails":
        return [s("measure_trails.py", "--campaign", name, *f)]
    if stage == "link":
        return [s("link_campaign.py", "--campaign", name)]
    if stage == "skybot":
        return [s("known_objects.py", "--campaign", name, "--only-missing")]
    if stage == "crossref":
        return [s("crossref_campaign.py", "--campaign", name)]
    if stage == "identify":
        return [s("identify_streaks.py", "--campaign", name)]
    if stage == "label":
        truth = [x for p in mpc_truth.get(name, []) for x in ("--mpc-truth", f"{name}={p}")]
        return [s("auto_label.py", "--campaign", name, *truth)]
    if stage == "audit":
        return [s("audit_campaign.py", "--campaign", name)]
    raise ValueError(f"unknown stage {stage!r}")


def run(conn: sqlite3.Connection, campaign: sqlite3.Row, stages: list[str], log_root: Path, mpc_truth: dict,
        force: bool = False, runner=subprocess.run) -> list[dict]:
    """Run the stages in order; stop at the first failure. Returns one record per stage run."""
    log = logger_for(log_root, campaign["name"])
    results = []
    with CampaignLock(log_root, campaign["name"]) as lock:
        if lock.stale_taken_over:
            log.warning("stale lock taken over")
        for stage in stages:
            rid = conn.execute("INSERT INTO runs (campaign_id, stage, status) VALUES (?, ?, 'running')", (campaign["id"], stage)).lastrowid
            conn.commit()
            t0, out, status = time.time(), [], "ok"
            for cmd in stage_commands(conn, campaign, stage, mpc_truth, force):
                log.info("%s: %s", stage, " ".join(cmd[3:]))
                p = runner(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT))
                out.append((p.stdout or "") + (p.stderr or ""))
                for line in (p.stdout or "").splitlines():
                    log.info("  %s", line)
                if p.returncode != 0:
                    status = "failed"
                    log.error("%s failed (exit %s): %s", stage, p.returncode, (p.stderr or "")[-2000:])
                    break
            tail = "\n".join(out)[-1500:]
            conn.execute("UPDATE runs SET status = ?, finished_at = datetime('now'), seconds = ?, summary = ? WHERE id = ?",
                         (status, time.time() - t0, tail, rid))
            conn.commit()
            results.append({"stage": stage, "status": status, "seconds": round(time.time() - t0, 1)})
            if status != "ok":
                break
    return results


def content_signature(conn: sqlite3.Connection, campaign_id: int) -> dict:
    """Soak test (A10.4): what the pipeline produced, without ids or timestamps - a second run of
    an unchanged campaign must leave this identical."""
    q = lambda sql: conn.execute(sql, (campaign_id,)).fetchone()
    j = "(SELECT id FROM jobs WHERE campaign_id = ?)"
    return {
        "candidates": tuple(q(f"SELECT COUNT(*), ROUND(SUM(ra), 6), ROUND(SUM(rb_score), 6), SUM(rejection_reason = ''), "
                              f"SUM(trail_candidate), SUM(on_streak), SUM(stationary), GROUP_CONCAT(DISTINCT match_status) "
                              f"FROM candidates WHERE job_id IN {j}")),
        "auto_labels": tuple(q(f"SELECT SUM(auto_label = 'real'), SUM(auto_label = 'bogus'), SUM(auto_label = 'satellite') "
                               f"FROM candidates WHERE job_id IN {j}")),
        "tracklets": tuple(q("SELECT COUNT(*), SUM(n), ROUND(SUM(COALESCE(rms_arcsec, 0)), 6), SUM(confidence = 'high') "
                             "FROM tracklets WHERE campaign_id = ?")),
        "trails": tuple(q(f"SELECT COUNT(*), ROUND(SUM(length_px), 4), ROUND(SUM(COALESCE(flux, 0)), 2) FROM trails WHERE job_id IN {j}")),
        "streaks": tuple(q(f"SELECT COUNT(*), ROUND(SUM(length_px), 4), GROUP_CONCAT(identified_name) FROM streaks WHERE job_id IN {j}")),
        "known_objects": tuple(q(f"SELECT COUNT(*), ROUND(SUM(ra), 6) FROM known_objects WHERE job_id IN {j}")),
    }


def describe(results: list[dict]) -> str:
    return json.dumps(results)
