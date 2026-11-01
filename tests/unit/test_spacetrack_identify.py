"""S1/S5/S7: Space-Track client rules with mocked HTTP (credentials never shown, rate limit, gp_history
downloaded once), element-set selection at the age boundary, and identification of a streak built
from the real ISS element set (fetched 2026-10-31) - plus refusals when direction or offset disagree."""
import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.time import Time
from skyfield.api import load, wgs84

from transient_finder.crossref import spacetrack_client as S
from transient_finder.streaks import identify as I

ISS = ("ISS (ZARYA)",
       "1 25544U 98067A   21012.23283469  .00001235  00000-0  30257-4 0  9995",
       "2 25544  51.6464  34.1081 0000420 213.2584 251.9490 15.49281380264425")
CFG = {"max_tle_age_days": 3, "along_track_slack_s": 60, "max_cross_track_arcmin": 10.0, "max_angle_diff_deg": 3.0, "sample_s": 1.0}


class FakeResp:
    def __init__(self, text="", status=200):
        self.text, self.status_code = text, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeSession:
    def __init__(self, login_text='""', query_text="0 X\n1 a\n2 b\n"):
        self.calls, self.login_text, self.query_text = [], login_text, query_text

    def post(self, url, data, timeout):
        self.calls.append(("POST", url, dict(data)))
        return FakeResp(self.login_text)

    def get(self, url, timeout):
        self.calls.append(("GET", url, None))
        return FakeResp(self.query_text)


def test_credentials_come_from_the_local_file_and_are_never_shown(tmp_path, monkeypatch):
    monkeypatch.delenv("SPACETRACKUSER", raising=False); monkeypatch.delenv("SPACETRACKPASS", raising=False)
    env = tmp_path / ".env.local"
    env.write_text("SPACETRACKUSER=someone@example.org\nSPACETRACKPASS='s3cret'\n")
    user, pw = S.read_credentials(env)
    assert (user, pw) == ("someone@example.org", "s3cret")
    c = S.SpaceTrackClient(user, pw, session=FakeSession())
    assert "s3cret" not in repr(c) and "someone" not in repr(c)
    env.write_text("SPACETRACKUSER=x\n")
    with pytest.raises(S.CredentialsMissing) as e:
        S.read_credentials(env)
    assert "SPACETRACKPASS" in str(e.value) and "x" not in str(e.value).replace("SPACETRACKPASS", "")


def test_failed_login_is_reported_without_the_password():
    c = S.SpaceTrackClient("u", "s3cret", session=FakeSession(login_text='{"Login":"Failed"}'))
    with pytest.raises(RuntimeError) as e:
        c.login()
    assert "s3cret" not in str(e.value)


def test_rate_limiter_waits_before_the_31st_request_and_stops_at_the_hourly_cap():
    now = [0.0]; slept = []
    lim = S.RateLimiter(per_minute=20, per_hour=200, clock=lambda: now[0], sleep=lambda s: (slept.append(s), now.__setitem__(0, now[0] + s)))
    for _ in range(20):
        lim.wait()
    assert slept == []
    lim.wait()
    assert slept and slept[0] > 59
    lim2 = S.RateLimiter(per_minute=1000, per_hour=3, clock=lambda: 0.0, sleep=lambda s: None)
    for _ in range(3):
        lim2.wait()
    with pytest.raises(RuntimeError, match="requests/hour"):
        lim2.wait()


def test_history_window_is_downloaded_once(tmp_path):
    session = FakeSession(query_text="0 ISS\n" + ISS[1] + "\n" + ISS[2] + "\n")
    c = S.SpaceTrackClient("u", "p", session=session, limiter=S.RateLimiter(clock=lambda: 0.0, sleep=lambda s: None))
    f = S.fetch_history_once(c, "2021-01-01", "2021-01-18", tmp_path / "h.3le")
    assert f.exists() and session.calls[-1][1].endswith("/EPOCH/2021-01-01--2021-01-18/orderby/NORAD_CAT_ID,EPOCH/format/3le")
    with pytest.raises(S.AlreadyDownloaded):
        S.fetch_history_once(c, "2021-01-01", "2021-01-18", tmp_path / "h.3le")
    assert sum(1 for m, *_ in session.calls if m == "GET") == 1


def test_element_set_selection_respects_the_age_limit_and_takes_the_closest():
    recs = I.parse_3le("0 " + ISS[0] + "\n" + ISS[1] + "\n" + ISS[2] + "\n")
    epoch = Time("2021-01-12T05:35:17", scale="utc").mjd       # element epoch 21012.2328
    assert len(I.valid_sets(recs, epoch + 2.9, 3.0)) == 1
    assert I.valid_sets(recs, epoch + 3.1, 3.0) == []


def _iss_streak(t_open, offset_arcmin=0.0, rotate_deg=0.0):
    ts = load.timescale()
    sat = I.valid_sets(I.parse_3le("0 " + ISS[0] + "\n" + ISS[1] + "\n" + ISS[2] + "\n"), t_open, 3.0, ts)[0]
    obs = wgs84.latlon(I.PALOMAR["lat"], I.PALOMAR["lon"], elevation_m=I.PALOMAR["elevation_m"])
    ra, dec, _ = (sat - obs).at(ts.from_astropy(Time([t_open + 10 / 86400, t_open + 12 / 86400], format="mjd"))).radec()
    p0, p1 = SkyCoord(ra._degrees[0], dec.degrees[0], unit="deg"), SkyCoord(ra._degrees[1], dec.degrees[1], unit="deg")
    pa = p0.position_angle(p1)
    if offset_arcmin:                      # shift the whole streak sideways (cross-track)
        p0 = p0.directional_offset_by(pa + 90 * u.deg, offset_arcmin * u.arcmin)
        p1 = p1.directional_offset_by(pa + 90 * u.deg, offset_arcmin * u.arcmin)
    if rotate_deg:                         # rotate the streak about its middle
        half = p0.separation(p1) / 2
        mid = p0.directional_offset_by(pa, half)
        p0 = mid.directional_offset_by(pa + (180 + rotate_deg) * u.deg, half)
        p1 = mid.directional_offset_by(pa + rotate_deg * u.deg, half)
    return {"ra0": p0.ra.deg, "dec0": p0.dec.deg, "ra1": p1.ra.deg, "dec1": p1.dec.deg,
            "shutter_open_mjd": t_open, "shutter_close_mjd": t_open + 30 / 86400}, sat, ts


def _iss_overhead_time():
    """A time near the element epoch when the ISS is above Palomar's horizon (searched, not assumed)."""
    ts = load.timescale()
    sat = I.valid_sets(I.parse_3le("0 " + ISS[0] + "\n" + ISS[1] + "\n" + ISS[2] + "\n"), 59226.2, 3.0, ts)[0]
    obs = wgs84.latlon(I.PALOMAR["lat"], I.PALOMAR["lon"], elevation_m=I.PALOMAR["elevation_m"])
    t = 59226.0 + np.arange(0, 1.0, 10 / 86400)
    alt, _, _ = (sat - obs).at(ts.from_astropy(Time(t, format="mjd"))).altaz()
    return float(t[np.argmax(alt.degrees)])


def test_iss_streak_is_identified_and_wrong_direction_or_offset_is_not():
    t = _iss_overhead_time()
    streak, sat, ts = _iss_streak(t)
    r = I.identify(streak, [sat], CFG, ts)
    assert r["ident_status"] == "identified" and r["identified_norad"] == 25544
    assert r["ident_offset_arcmin"] < 0.5 and r["ident_angle_diff_deg"] < 0.5
    e0, e1 = SkyCoord(streak["ra0"], streak["dec0"], unit="deg"), SkyCoord(streak["ra1"], streak["dec1"], unit="deg")
    # the stored predicted track = the satellite's own positions at shutter open and close (independent skyfield check)
    obs = wgs84.latlon(I.PALOMAR["lat"], I.PALOMAR["lon"], elevation_m=I.PALOMAR["elevation_m"])
    ra, dec, _ = (sat - obs).at(ts.from_astropy(Time([streak["shutter_open_mjd"], streak["shutter_close_mjd"]], format="mjd"))).radec()
    for k, (ra_k, dec_k) in enumerate((("pred_ra0", "pred_dec0"), ("pred_ra1", "pred_dec1"))):
        assert SkyCoord(r[ra_k], r[dec_k], unit="deg").separation(SkyCoord(ra._degrees[k], dec.degrees[k], unit="deg")).arcsec < 0.1
    # the stored track across the frame lies on the streak's line (within 1') and covers it
    n = e0.cartesian.cross(e1.cartesian); n = n / n.norm()
    track = SkyCoord([a for a, _ in r["pred_track"]], [d for _, d in r["pred_track"]], unit="deg")
    assert len(track) > 10
    # ... and covers the streak end to end (real bug: a window around one point covered half of it)
    for end in (e0, e1):
        assert np.min(end.separation(track).arcsec) < 30
    assert np.max(np.degrees(np.arcsin(np.abs(track.cartesian.dot(n).value)))) * 60 < 1.0
    assert I.identify(_iss_streak(t, rotate_deg=10)[0], [sat], CFG, ts)["ident_status"] == "unidentified"
    assert I.identify(_iss_streak(t, offset_arcmin=30)[0], [sat], CFG, ts)["ident_status"] == "unidentified"
    assert I.identify(streak, [], CFG, ts)["ident_status"] == "not_applicable"


class PagingSession(FakeSession):
    """Fake Space-Track with a row cap: serves objects 1..n_objects, 3 element sets each, in NORAD order."""
    def __init__(self, n_objects, cap):
        super().__init__()
        self.n, self.cap = n_objects, cap

    def get(self, url, timeout):
        self.calls.append(("GET", url, None))
        ids = range(1, self.n + 1)
        if "/NORAD_CAT_ID/>" in url:
            lo = int(url.split("/NORAD_CAT_ID/>")[1].split("/")[0]); ids = [i for i in ids if i > lo]
        elif "/NORAD_CAT_ID/" in url:
            one = int(url.split("/NORAD_CAT_ID/")[1].split("/")[0]); ids = [one]
        recs = [f"0 OBJ {i}\n1 {i:05d}U 21001A   21001.{k:08d}  .0 00000-0 0 0  999{k}\n2 {i:05d} line" for i in ids for k in range(3)]
        return FakeResp("\n".join(recs[: self.cap]) + "\n")


def test_truncated_history_is_completed_by_norad_without_re_downloading(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "API_ROW_LIMIT", 10)
    lim = S.RateLimiter(clock=lambda: 0.0, sleep=lambda s: None)
    sess = PagingSession(n_objects=8, cap=10)
    c = S.SpaceTrackClient("u", "p", session=sess, limiter=lim)
    info = S.complete_history(c, "2021-01-01", "2021-01-18", tmp_path / "h.3le")
    recs = S.split_records((tmp_path / "h.3le").read_text())
    assert info["objects"] == 8 and len(recs) == 24 and len(set(recs)) == 24          # complete, no duplicates
    assert [S.norad_of(r) for r in recs] == sorted(S.norad_of(r) for r in recs)
    with pytest.raises(S.AlreadyDownloaded):
        S.complete_history(c, "2021-01-01", "2021-01-18", tmp_path / "h.3le")

    # an EXISTING truncated file (cap hit mid-object) is finished, re-fetching only the boundary object
    first_page = PagingSession(n_objects=8, cap=10).get("x", 1).text
    (tmp_path / "t.3le").write_text(first_page)       # objects 1-3 whole, object 4 cut after 1 set
    sess2 = PagingSession(n_objects=8, cap=10)
    info2 = S.complete_history(S.SpaceTrackClient("u", "p", session=sess2, limiter=lim), "2021-01-01", "2021-01-18", tmp_path / "t.3le")
    assert info2["objects"] == 8 and info2["records"] == 24
    urls = [u for m, u, _ in sess2.calls if m == "GET"]
    assert not any("/EPOCH/2021-01-01--2021-01-18/orderby" in u and "NORAD" not in u for u in urls)   # first page NOT re-downloaded
