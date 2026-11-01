"""The one place that owns time (amendment section T, user requirement 2026-10-30).

A campaign is a sky region plus a UTC time window [start, end). Every data source must be
time-consistent with that window:
- science frames: mid-exposure inside the window;
- reference images: built entirely BEFORE the window starts (a transient inside the window
  must never be part of its own reference, or it subtracts itself away);
- ephemerides / satellite orbits / star positions: evaluated at each frame's mid-exposure epoch,
  using only orbit element sets close enough in time to that epoch to be valid.

One epoch convention everywhere: MID-EXPOSURE UTC. Real finding (amendment V14/V15): ZTF's
OBSMJD is ~1 s before shutter open, MPC's I41 times are shutter-open, and a trailed source's
centroid is at mid-exposure — mixing them produced a 4.80" "detection error" that is 1.84" once
everything is put on the same epoch.
"""
from dataclasses import dataclass

import astropy.units as u
import numpy as np
from astropy.io import fits
from astropy.time import Time


class TimelineViolation(Exception):
    """A record is not time-consistent with its campaign window (amendment T3)."""


def parse_utc(text: str) -> Time:
    """Parse an explicit UTC date-TIME. Accepts 'YYYY-MM-DDTHH:MM[:SS[.fff]]' or the same with a
    space, optionally suffixed 'Z', '+00' or '+00:00' (IRSA's style). A bare date is refused —
    the window is D1:T1 -> D2:T2, so the time must be stated, not assumed to be midnight — and
    any non-UTC offset is refused rather than silently converted."""
    s = text.strip()
    for suffix in ("+00:00", "+00", "Z"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
            break
    else:
        if len(s) > 10 and ("+" in s[10:] or "-" in s[10:]):
            raise TimelineViolation(f"only UTC times are accepted, got offset in {text!r}")
    s = s.replace(" ", "T", 1)
    if "T" not in s:
        raise TimelineViolation(f"a time of day is required (D:T), got date only: {text!r}")
    if s.count(":") == 1:
        s += ":00"
    try:
        return Time(s, format="isot", scale="utc")
    except ValueError as exc:
        raise TimelineViolation(f"unparseable UTC date-time {text!r}: {exc}") from exc


@dataclass(frozen=True)
class TimeWindow:
    """Half-open [start, end) in UTC."""
    start: Time
    end: Time

    def __post_init__(self):
        if not self.start < self.end:
            raise TimelineViolation(f"window start {self.start.isot} is not before end {self.end.isot}")

    @classmethod
    def from_iso(cls, start: str, end: str) -> "TimeWindow":
        return cls(parse_utc(start), parse_utc(end))

    def contains(self, t: Time) -> bool:
        return bool(self.start <= t) and bool(t < self.end)

    @property
    def start_iso(self) -> str:
        return self.start.isot

    @property
    def end_iso(self) -> str:
        return self.end.isot


def frame_epoch(header: fits.Header) -> tuple[Time, str]:
    """Mid-exposure UTC of a ZTF frame, and which keywords it came from. Prefers the real
    shutter times (SHUTOPEN/SHUTCLSD, present in real ZTF headers — amendment V5/V14); falls back
    to OBSMJD + EXPTIME/2 (OBSMJD is ~start of exposure); refuses if neither is usable."""
    if "SHUTOPEN" in header and "SHUTCLSD" in header:
        opened = Time(header["SHUTOPEN"], format="isot", scale="utc")
        closed = Time(header["SHUTCLSD"], format="isot", scale="utc")
        if not opened < closed:
            raise TimelineViolation(f"SHUTCLSD {closed.isot} is not after SHUTOPEN {opened.isot}")
        return opened + (closed - opened) / 2, "SHUTOPEN/SHUTCLSD"
    if "OBSMJD" in header and "EXPTIME" in header:
        start = Time(float(header["OBSMJD"]), format="mjd", scale="utc")
        return start + float(header["EXPTIME"]) / 2 * u.s, "OBSMJD+EXPTIME/2"
    raise TimelineViolation("header has neither SHUTOPEN/SHUTCLSD nor OBSMJD+EXPTIME")


def metadata_epoch(obsjd: float, exptime_s: float) -> Time:
    """Mid-exposure estimated from IRSA search metadata (obsjd ~ start of exposure), used to
    filter frames BEFORE downloading. The authoritative epoch is frame_epoch() on the real
    header, re-checked at processing time."""
    return Time(float(obsjd), format="jd", scale="utc") + float(exptime_s) / 2 * u.s


def require_in_window(t: Time, window: TimeWindow, what: str) -> None:
    if not window.contains(t):
        raise TimelineViolation(
            f"{what} at {t.isot} is outside the campaign window [{window.start_iso}, {window.end_iso})")


def reference_is_valid(reference_end: Time, window: TimeWindow) -> bool:
    """A reference image is usable only if built ENTIRELY before the window starts (user
    decision D7): its last input frame must precede the window start."""
    return bool(reference_end < window.start)


def element_set_is_valid(set_epoch: Time, obs_epoch: Time, max_age_days: float) -> bool:
    """Satellite orbital elements are only trustworthy close to their own epoch (SGP4 error
    grows with time in both directions). Real failure this prevents (review F3): Oct-2026 TLEs
    were used to predict Dec-2024 and Aug-2026 positions."""
    return bool(abs((obs_epoch - set_epoch).to_value(u.day)) <= max_age_days)


def shift_by_rate(ra_deg: float, dec_deg: float, ra_rate_arcsec_h: float, dec_rate_arcsec_h: float,
                  from_t: Time, to_t: Time) -> tuple[float, float]:
    """Move a position along its sky motion from one epoch to another. ra_rate must be
    dRA*cos(Dec) (on-sky arcsec/hour), the convention MPC/SkyBoT-style rates use. Linear — valid
    over seconds-to-minutes (e.g. putting an MPC shutter-open position on the mid-exposure epoch),
    not over days for a fast close-approach object."""
    hours = (to_t - from_t).to_value(u.hour)
    dec_new = dec_deg + dec_rate_arcsec_h * hours / 3600.0
    ra_new = ra_deg + ra_rate_arcsec_h * hours / 3600.0 / np.cos(np.radians(dec_deg))
    return ra_new % 360.0, dec_new
