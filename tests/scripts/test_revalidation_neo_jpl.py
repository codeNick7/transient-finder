"""Re-validation of recent NEOs ZTF did NOT report (user decision 2026-11-01; plan
tests_neo_jpl_2026-11-13, T2). Truth for these objects is JPL Horizons at each frame's
mid-exposure, so every step from frame selection to scoring is checked here:

- scripts/select_revalidation_targets.py  jpl_frames_for_night  (which ZTF frames contain it)
- scripts/seed_revalidation.py            neo_jpl_plan          (its truth file and cones)
- scripts/revalidate.py                   jpl_positions         (JPL position per processed job)
- transient_finder.evaluation.revalidation.assess_neo on that JPL truth file.

Horizons and IRSA are faked at the client functions; nothing touches the network or the real
docs/validation/ directory (the scripts' OUT/REPO_ROOT are redirected into tmp_path)."""
import json

import numpy as np
import pytest
from astropy.time import Time

from tests.scripts.conftest import SCRIPTS_DIR, insert_job
from transient_finder import campaigns
from transient_finder.evaluation import revalidation as R
from transient_finder.ingestion import horizons_client, irsa_client
from transient_finder.timeline import TimeWindow

NIGHT = "2026-07-01"
NIGHT0 = Time(f"{NIGHT}T00:00:00", scale="utc").mjd
RA0, RA_RATE = 359.97, 0.005          # deg at 02:00 UTC, deg/h: crosses RA 360 -> 0 at 08:00
DEC0, DEC_RATE = 5.0, 0.001
PIX_DEG = 1.01 / 3600


def load_script(name: str) -> dict:
    """A script's module namespace, without running main()."""
    path = SCRIPTS_DIR / name
    ns = {"__name__": "__script_under_test__", "__file__": str(path)}
    exec(compile(path.read_text(), str(path), "exec"), ns)
    return ns


def truth_pos(hours_utc: float) -> tuple[float, float]:
    h = hours_utc - 2.0
    return (RA0 + RA_RATE * h) % 360.0, DEC0 + DEC_RATE * h


def hourly_ephemeris():
    return [{"utc": f"2026-Jul-01 {h:02d}:00", "ra_deg": truth_pos(h)[0], "dec_deg": truth_pos(h)[1]} for h in range(2, 15)]


def frame(mid_hours: float, *, dec_offset=0.0, infobits=0, field=500):
    """An IRSA search-metadata row whose quadrant is centred on the object's position at
    mid-exposure (or dec_offset deg away from it). obsjd = shutter open = mid - 15 s."""
    ra, dec = truth_pos(mid_hours)
    mid_mjd = NIGHT0 + mid_hours / 24
    return {"obsjd": mid_mjd + 2400000.5 - 15 / 86400, "exptime": 30.0, "filtercode": "zr", "field": field,
            "maglimit": 20.5, "infobits": infobits, "seeing": 2.0, "crpix1": 1536.5, "crpix2": 1540.5,
            "crval1": ra, "crval2": dec + dec_offset, "cd11": -PIX_DEG, "cd12": 0.0, "cd21": 0.0, "cd22": PIX_DEG}


@pytest.fixture
def fake_night(temp_env, monkeypatch):
    """Ephemeris 02:00-14:00 hourly; the first IRSA query (at the 08:00 position) returns
    5 frames of which 2 are usable; each of the 2 extra queries (first / last hour) returns a
    duplicate of a kept frame plus one new usable frame on another field."""
    first = [frame(7.5), frame(8.5),
             frame(1.0),                       # before the ephemeris span
             frame(9.0, dec_offset=2.0),       # object not on this quadrant
             frame(10.0, infobits=4)]          # ZTF-fatal bit 2
    later = [frame(7.5), frame(12.0, field=501)]
    calls = []

    def search(ra, dec, start, end):
        calls.append((ra, dec, start, end))
        return first if len(calls) == 1 else later

    monkeypatch.setattr(horizons_client, "ephemeris_range", lambda d, a, b, step="1 d", site="I41": hourly_ephemeris())
    monkeypatch.setattr(irsa_client, "search_science_frames", search)
    return {**temp_env, "calls": calls}


def test_jpl_frames_keep_only_usable_frames_on_the_footprint_across_ra_360(fake_night):
    ns = load_script("select_revalidation_targets.py")
    out = ns["jpl_frames_for_night"]("2026 AB1", NIGHT, fake_night["config"]["quality"])
    hours = [round((o["mid_mjd"] - NIGHT0) * 24, 4) for o in out]
    assert hours == [7.5, 8.5, 12.0]                              # sorted, no duplicate of 07:30
    for o, h in zip(out, hours):
        ra, dec = truth_pos(h)
        assert 0.0 <= o["ra"] < 360.0
        # interpolated across the 360/0 wrap: within 1e-5 deg (0.04"), not ~180 deg off
        assert abs((o["ra"] - ra + 180) % 360 - 180) < 1e-5 and abs(o["dec"] - dec) < 1e-5
    assert {o["field"] for o in out} == {500, 501}
    assert fake_night["calls"][0][2:] == (NIGHT, "2026-07-02") and len(fake_night["calls"]) == 3


def _target():
    def f(h):
        ra, dec = truth_pos(h) if h < 24 else (10.0, 6.0)
        return {"mid_mjd": NIGHT0 + h / 24, "ra": ra, "dec": dec}
    return {"designation": "2026 AB1",
            "nights": [{"night": "2026-07-01", "vmag": 19.1, "frames": [f(7.5), f(8.5)]},
                       # frames 10 and 40 minutes after midnight UTC: the -20 min pad is clipped at the night start
                       {"night": "2026-07-02", "vmag": 18.8, "frames": [f(24 + 10 / 60), f(24 + 40 / 60)]}]}


@pytest.fixture
def seeded(temp_env, monkeypatch, tmp_path):
    """neo_jpl_plan run with Horizons faked: each position is the frame's own (ra, dec) + 0.5" in Dec."""
    asked = []

    def positions(designation, jds, site="I41"):
        asked.append((designation, list(jds)))
        t = _target()
        frames = [f for n in t["nights"] for f in n["frames"]]
        return [{"ra_deg": f["ra"], "dec_deg": f["dec"] + 0.5 / 3600} for f in frames]

    monkeypatch.setattr(horizons_client, "positions", positions)
    ns = load_script("seed_revalidation.py")
    ns["REPO_ROOT"] = tmp_path
    ns["OUT"] = tmp_path / "docs" / "validation" / "revalidation"
    plan = ns["neo_jpl_plan"](_target(), write=True)
    return {**temp_env, "plan": plan, "asked": asked, "truth_path": tmp_path / plan["truth_file"]}


def test_neo_jpl_plan_writes_horizons_truth_at_each_mid_exposure(seeded):
    plan, t = seeded["plan"], _target()
    frames = [f for n in t["nights"] for f in n["frames"]]
    assert seeded["asked"] == [("2026 AB1", [f["mid_mjd"] + 2400000.5 for f in frames])]
    doc = json.loads(seeded["truth_path"].read_text())
    assert doc["object"] == "2026 AB1" and "did not report" in doc["source"]
    obs = doc["observations"]
    assert [o["mjd"] for o in obs] == [f["mid_mjd"] for f in frames]
    assert [o["dec_deg"] for o in obs] == pytest.approx([f["dec"] + 0.5 / 3600 for f in frames])
    assert [o["mag"] for o in obs] == [19.1, 19.1, 18.8, 18.8]       # the night's V from the ephemeris
    assert {o["band"] for o in obs} == {"V"} and {o["obscode"] for o in obs} == {"JPL"}
    assert plan["campaign"] == "reval-neo-2026ab1" and plan["truth_source"] == "jpl"
    assert plan["truth_file"] == "docs/validation/revalidation/truth/neo_jpl_2026_AB1.json"
    assert plan["window"] == ["2026-07-01T00:00", "2026-07-03T00:00"]
    c1, c2 = plan["cones"]
    assert c1["within"] == ["2026-07-01T07:10", "2026-07-01T08:50"]
    assert c2["within"] == ["2026-07-02T00:00", "2026-07-02T01:00"]   # clipped at the night start
    assert c1["ra"] == pytest.approx(np.median([frames[0]["ra"], frames[1]["ra"]]), abs=1e-6)


def _campaign_with_jobs(env, plan, epoch_shift_s=0.0, detect=(0, 1, 2)):
    """Detected jobs at the truth file's mid-exposures (shifted by epoch_shift_s); a candidate
    0.3" east of the JPL position on the jobs listed in `detect`."""
    conn = env["conn"]
    cid = campaigns.ensure_campaign(conn, plan["campaign"], TimeWindow.from_iso(*plan["window"]))["id"]
    obs = json.loads(env["truth_path"].read_text())["observations"]
    jobs = []
    for k, o in enumerate(obs):
        mid = o["mjd"] + epoch_shift_s / 86400
        jobs.append(insert_job(conn, night=o["utc"][:10], obsmjd=mid - 16 / 86400, status="detected",
                               campaign_id=cid, epoch_mid_mjd=mid, url=f"https://example.invalid/{k}.fits"))
        if k in detect:
            conn.execute("INSERT INTO candidates (job_id, patch_id, night, filtercode, ra, dec, diff_image_path, mag_auto, "
                         "rb_score, rejection_reason, match_status) VALUES (?, 'p1', ?, 'zr', ?, ?, 'd', ?, 0.9, '', 'unmatched')",
                         (jobs[-1], o["utc"][:10], (o["ra_deg"] + 0.3 / 3600 / np.cos(np.radians(o["dec_deg"]))) % 360,
                          o["dec_deg"], o["mag"] + 0.1))
    conn.commit()
    return cid, jobs, obs


def test_unreported_neo_scored_against_its_jpl_truth_end_to_end(seeded, monkeypatch):
    cid, jobs, obs = _campaign_with_jobs(seeded, seeded["plan"])
    monkeypatch.setattr(horizons_client, "positions",
                        lambda d, jds, site="I41": [{"ra_deg": o["ra_deg"], "dec_deg": o["dec_deg"]} for o in obs])
    jpl, err = load_script("revalidate.py")["jpl_positions"](seeded["conn"], cid, "2026 AB1")
    assert err is None and sorted(jpl) == sorted(jobs)
    r = R.assess_neo(seeded["conn"], cid, seeded["truth_path"], jpl)
    by = {c["check"]: c for c in r["checks"]}
    assert r["target"] == "2026 AB1" and r["mpc_exposures_on_frames"] == 4
    assert by["recovered"]["passed"] is True and by["recovered"]["value"] == "3/4 MPC exposures"
    assert by["astrometry"]["passed"] is True
    assert by["astrometry"]["value"]["jpl"] == pytest.approx(0.3, abs=0.01)
    assert by["photometry"]["passed"] is True                       # V from Horizons vs mag_auto 0.1 fainter
    # no tracklet and no trail of its own: found where JPL says, but not 'confirmed' (README §3)
    assert by["motion_detected"]["passed"] is False and r["tier"] == "likely" and r["score"] == 50.0
    assert [p["candidate_id"] is not None for p in r["per_frame"]] == [True, True, True, False]


def test_unreported_neo_on_frames_more_than_60s_off_is_not_observable(seeded):
    """2026 case 310737: public frames 66 s from the reported exposures are not the same exposure."""
    cid, _, _ = _campaign_with_jobs(seeded, seeded["plan"], epoch_shift_s=66.0)
    r = R.assess_neo(seeded["conn"], cid, seeded["truth_path"])
    assert r["tier"] == "not_observable" and r["score"] is None and r["mpc_exposures_on_frames"] == 0


def test_jpl_positions_records_a_horizons_failure_instead_of_dropping_it(seeded, monkeypatch):
    cid, _, _ = _campaign_with_jobs(seeded, seeded["plan"])

    def boom(d, jds, site="I41"):
        raise ValueError("Horizons returned 3 rows for 4 times")

    monkeypatch.setattr(horizons_client, "positions", boom)
    jpl, err = load_script("revalidate.py")["jpl_positions"](seeded["conn"], cid, "2026 AB1")
    assert jpl == {} and err == "ValueError: Horizons returned 3 rows for 4 times"
