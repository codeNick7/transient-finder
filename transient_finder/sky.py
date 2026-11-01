"""Sky-box SQL prefilters that are correct at RA 0/360 and at high declination (review B7: the
candidate box and tiling used `ra BETWEEN ra0 - r AND ra0 + r` - empty or wrong across RA 0, and
too narrow in RA by 1/cos(Dec) away from the equator). The box is only a prefilter: callers still
measure the true angular separation."""
import math


def ra_half_width_deg(dec_deg: float, radius_deg: float) -> float:
    """Half-width in RA of a box containing every point within radius_deg of a point at dec_deg
    (360 when the circle reaches a pole)."""
    if abs(dec_deg) + radius_deg >= 90.0:
        return 360.0
    return min(360.0, math.degrees(math.asin(min(1.0, math.sin(math.radians(radius_deg)) /
                                                 math.cos(math.radians(dec_deg))))))


def box_sql(ra_deg: float, dec_deg: float, radius_deg: float, ra_col: str = "ra", dec_col: str = "dec") -> tuple[str, list]:
    """(SQL fragment, params) selecting rows inside the RA/Dec box around (ra, dec), wrap-safe."""
    lo_dec, hi_dec = dec_deg - radius_deg, dec_deg + radius_deg
    half = ra_half_width_deg(dec_deg, radius_deg)
    if half >= 180.0:
        return f"({dec_col} BETWEEN ? AND ?)", [lo_dec, hi_dec]
    lo, hi = (ra_deg - half) % 360.0, (ra_deg + half) % 360.0
    if lo <= hi:
        return f"({dec_col} BETWEEN ? AND ? AND {ra_col} BETWEEN ? AND ?)", [lo_dec, hi_dec, lo, hi]
    return f"({dec_col} BETWEEN ? AND ? AND ({ra_col} >= ? OR {ra_col} <= ?))", [lo_dec, hi_dec, lo, hi]
