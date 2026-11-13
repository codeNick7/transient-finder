"""JPL Horizons client (plan tests_neo_jpl_2026-11-13, T1). HTTP is faked at requests.get.

Horizons answers a TLIST query with its rows SORTED BY TIME, not in the order the times were
given (measured 2026-11-01). positions() must ask in time order and hand the rows back in the
caller's order; a regression would silently assign positions to the wrong frames."""
import pytest

from transient_finder.ingestion import horizons_client


class _Resp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def _row(utc, ra, dec):
    return f" {utc}     {ra:.9f}   {dec:.9f}      0.185      0.150"


def _fake_horizons(monkeypatch, rows_for_tlist):
    """requests.get replaced: records the TLIST it was asked for and answers the rows that
    rows_for_tlist(sorted_jds) builds, in TIME order (as the real service does)."""
    calls = []

    def get(url, params=None, timeout=None):
        jds = [float(t.strip("'")) for t in params["TLIST"].split()]
        calls.append({"url": url, "params": params, "jds": jds})
        rows = rows_for_tlist(jds)
        return _Resp({"result": "header\n$$SOE\n" + "\n".join(rows) + "\n$$EOE\ntail"})

    monkeypatch.setattr(horizons_client.requests, "get", get)
    return calls


def test_positions_asks_in_time_order_and_returns_rows_in_request_order(monkeypatch):
    # each row's RA encodes its JD, so a mis-assignment is visible
    calls = _fake_horizons(monkeypatch, lambda jds: [_row(f"2026-Jul-01 0{k}:00:00.000", 100.0 + (jd - 2461222.0), 5.0)
                                                    for k, jd in enumerate(sorted(jds))])
    jds = [2461222.30, 2461222.10, 2461222.20]                     # NOT in time order
    out = horizons_client.positions("2026 MV1", jds)
    assert calls[0]["jds"] == sorted(jds)                         # asked in time order
    assert calls[0]["params"]["COMMAND"] == "'DES=2026 MV1;'" and calls[0]["params"]["CENTER"] == "'I41@399'"
    assert [round(r["ra_deg"], 6) for r in out] == [100.30, 100.10, 100.20]   # caller's order


def test_positions_raises_on_a_row_count_mismatch(monkeypatch):
    _fake_horizons(monkeypatch, lambda jds: [_row("2026-Jul-01 01:00:00.000", 100.0, 5.0)])
    with pytest.raises(ValueError, match="1 rows for 2 times"):
        horizons_client.positions("2026 MV1", [2461222.1, 2461222.2])


def test_positions_raises_when_horizons_has_no_ephemeris(monkeypatch):
    monkeypatch.setattr(horizons_client.requests, "get",
                        lambda url, params=None, timeout=None: _Resp({"result": "No matches found."}))
    with pytest.raises(ValueError, match="no ephemeris"):
        horizons_client.positions("2099 ZZ99", [2461222.1])


CSV_RESULT = """header
 Date__(UT)__HR:MN, , , R.A.___(ICRF), DEC____(ICRF), dRA*cosD, d(DEC)/dt,  APmag,  S-brt,    S-O-T,/r,
************************************************************************************************
$$SOE
 2026-Jul-01 08:00, , , 359.990000000, -12.500000000, 150.5, -20.25, 19.21, n.a., 121.5,/L,
 2026-Jul-02 08:00,*, , 0.010000000, -12.400000000, n.a., 3.0, n.a., n.a., 95.0,/T,
$$EOE
tail"""


def test_csv_ephemeris_columns_found_by_header_name_and_na_is_none():
    a, b = horizons_client.parse_csv_ephemeris(CSV_RESULT)
    assert a == {"utc": "2026-Jul-01 08:00", "ra_deg": 359.99, "dec_deg": -12.5, "ra_rate_arcsec_h": 150.5,
                 "dec_rate_arcsec_h": -20.25, "vmag": 19.21, "elong_deg": 121.5}
    assert b["ra_deg"] == 0.01 and b["ra_rate_arcsec_h"] is None and b["vmag"] is None and b["elong_deg"] == 95.0


def test_ephemeris_range_query_and_parse(monkeypatch):
    seen = {}

    def get(url, params=None, timeout=None):
        seen.update(params)
        return _Resp({"result": CSV_RESULT})

    monkeypatch.setattr(horizons_client.requests, "get", get)
    rows = horizons_client.ephemeris_range("(3200) Phaethon", "2026-07-01 08:00", "2026-07-02 08:00", "1 d")
    assert seen["COMMAND"] == "'3200;'" and seen["START_TIME"] == "'2026-07-01 08:00'" and seen["STEP_SIZE"] == "'1 d'"
    assert seen["CSV_FORMAT"] == "YES" and len(rows) == 2
